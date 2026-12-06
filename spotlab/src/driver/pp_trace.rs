//! Debug/gate trace of the stage-event engine (`SPOTLAB_PP_TRACE`).

/// SPOTLAB: PP package 3. When set (a file path), `spotlab-run` records the stage-event
/// trace of every pipelined PP worker and writes it there as JSONL (debug and the pp.md §8.3
/// gate; results are unchanged), documented in docs/schemas.md §6.1: one `{"kind": "meta", …}`
/// line per traced pool and stage count (`P`, `Q`, `budgets`, `kv`, `network`; a shrunk
/// restart adds its layout's line), one `{"kind": "batch", …}` line per submitted batch
/// (`stages` = its worker's `P`, submit time, `tau` = T/P, `stage_tau` under per-stage timing, entries `[request, attempt, start,
/// positions]`, per-stage `compute` `[start, end]`, hops `{boundary, start, end, wire_bytes}`,
/// retire time or null if dropped), then one `{"kind": "request", …}` line per request
/// (arrival, `prompt`, `output_target`, committed token times, TTFT and inter-token
/// intervals), then (PP package 4, with `--outputs full`) one `{"kind": "handoff", …}` line per
/// recorded P/D hand-off with its per-leg bytes.
pub const PP_TRACE_ENV: &str = "SPOTLAB_PP_TRACE";

/// Write `trace` as JSONL (see [`PP_TRACE_ENV`]).
pub fn write_pp_trace(
    trace: &inference_lab::simulation::PpTrace,
    handoffs: &[super::HandoffRec],
    path: &std::path::Path,
) -> Result<(), String> {
    use std::io::Write;
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = std::io::BufWriter::new(file);
    let mut line = |v: serde_json::Value| writeln!(out, "{v}").map_err(|e| e.to_string());
    // Field names follow the pp_trace.v1 reference (tools/pp_reference) where it has one.
    for m in trace.pools.values() {
        line(serde_json::json!({
            "kind": "meta", "pool": m.pool, "P": m.stages, "Q": m.queue_depth,
            "budgets": {
                "max_num_batched_tokens": m.max_num_batched_tokens,
                "max_num_scheduled_tokens": m.max_num_scheduled_tokens,
                "long_prefill_token_threshold": m.long_prefill_token_threshold,
                "max_num_seqs": m.max_num_seqs,
            },
            "kv": { "num_blocks": m.kv_blocks, "block_size": m.block_size },
            "network": {
                "hop_latency_s": m.hop_latency_s, "wire_bytes_per_row": m.wire_bytes_per_row,
                "graph_mode": m.graph_mode,
            },
        }))?;
    }
    for b in &trace.batches {
        let mut v = serde_json::to_value(b).map_err(|e| e.to_string())?;
        // Per-stage [start, end] in stage order (null where a stage never started).
        let stages = b.stages as usize;
        let mut compute = vec![serde_json::Value::Null; stages.max(b.computes.len())];
        for c in &b.computes {
            compute[c.stage] = serde_json::json!([c.start, c.end]);
        }
        if let Some(o) = v.as_object_mut() {
            o.remove("computes");
        }
        v["compute"] = compute.into();
        v["kind"] = "batch".into();
        line(v)?;
    }
    for (id, r) in &trace.requests {
        let ttft = r.token_times.first().map(|t| t - r.arrival);
        let itl: Vec<f64> = r.token_times.windows(2).map(|w| w[1] - w[0]).collect();
        line(serde_json::json!({
            "kind": "request", "request_id": id, "arrival": r.arrival,
            "prompt": r.prompt_tokens, "output_target": r.output_tokens,
            "token_times": r.token_times, "ttft": ttft, "itl": itl,
        }))?;
    }
    // SPOTLAB: PP package 4 (review). Hand-offs with their legs (the gate compares per-leg
    // bytes); `legs` is empty for a single-flow hand-off, `moved` null while in flight.
    for h in handoffs {
        let done = h.end.is_some();
        let legs: Vec<serde_json::Value> = h
            .legs
            .iter()
            .map(|l| {
                serde_json::json!({ "src_slot": l.src_slot, "dst_slot": l.dst_slot,
                    "src_node": l.src_node, "dst_node": l.dst_node, "layers": l.layers,
                    "bytes": l.bytes, "moved": done.then_some(l.moved) })
            })
            .collect();
        line(serde_json::json!({
            "kind": "handoff", "request_id": h.request, "start": h.start, "end": h.end,
            "bytes": h.bytes, "outcome": h.outcome, "legs": legs,
        }))?;
    }
    out.flush().map_err(|e| e.to_string())
}
