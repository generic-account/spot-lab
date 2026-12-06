# PP stage-event reference (`tools/pp_reference`)

An independent reference model for the PP stage-event gate, `docs/design/pp.md` §8.3 item 3. It is built only from pp.md (§2, §3.2, §4, §5, §8.3–8.4) and the legacy scheduler on main, with no knowledge of the Rust PP code. It follows the §3.3 amendments (vLLM v0.32.0 source check). Each interpretation choice is listed in [`DECISIONS.md`](DECISIONS.md). Those choices are what the gate is meant to surface.

The model has one scheduler, one logical KV space and a FIFO of at most `Q` queue entries; an empty schedule is a zero-duration entry that takes a slot, and the engine blocks on the oldest entry (pp.md §3.3 A1). It runs `P` serial stage workers, and each worker runs `[recv b] compute b [send b]` per batch in submission order. A hop starts only once the sender has computed the batch *and* the receiver is ready for that batch. Batches retire in order at last-stage completion.

```
.venvs/tools/bin/python -m tools.pp_reference SPEC.json [SPEC2.toml ...] --out OUT.jsonl|DIR
.venvs/tools/bin/python -m tools.pp_reference.workloads --out specs/ [--scale 1] [--seed 0] [--Q-plus-one]
.venvs/tools/bin/python -m tools.pp_reference.compare REF SIM [--sim-format spotlab] [--events] [--invariants] [--json report.json]
.venvs/tools/bin/python -m pytest -q tools/tests/test_pp_reference.py tools/tests/test_legacy_gate.py
.venvs/tools/bin/python -m tools.pp_reference.legacy_gate --out DIR --bin bin/spotlab-run \
    --mooncake data/workloads/mooncake-conversation.c131072.jsonl     # legacy P=1 gate (D27-D30)
```

`legacy_gate.py` runs the reference at P = 1, Q = 1 against a legacy single-instance `spotlab-run` replica on identical inputs, with shared roofline timing from a hardware file (D28) and shared block identities (D29). It pairs per-request TTFT, TPOT, max gap and e2e, because legacy outputs have no per-token times. Result: `docs/design/reviews/legacy-gate-result.md`.

## Input spec (JSON or TOML)

```jsonc
{
  "case": "staggered",                      // label carried into the trace
  "pipeline": {"P": 4, "Q": 4},             // Q defaults to P (sync V1; P+1 = depth-only sensitivity);
                                            // "runner": "async_v2" (Q = P+1), "async_stop": "eos"/"max_tokens" (D32)
  "budgets": {
    "max_num_batched_tokens": 2048,         // input cap
    "max_num_scheduled_tokens": null,       // null = input cap; 1 <= scheduled <= input
    "long_prefill_token_threshold": 0,      // applied only if > 0 and running+waiting > 1
    "max_num_seqs": 256,
    "max_model_len": null                   // optional; longer requests are rejected; async V2 caps/clips at it (D32)
  },
  "kv": {"num_blocks": 3250, "block_size": 16, "prefix_caching": true},
  "stage_time": {"kind": "constant", "tau": 1.0},
  "stage_split": {"layers": [20, 20, 20, 20],          // optional per-stage timing (D31); absent =
                  "extras_s": [0.0, 0.0, 0.0, 0.003]}, //   equal split tau = T/P
  //   {"kind": "table",  "points": [[tokens, T], ...]}             full traversal T(b), tau = T/P
  //   {"kind": "affine", "base": a, "per_token": b,
  //    "per_context_token": c, "per_seq": d}                       T = a + b*N + c*sum(ctx) + d*seqs
  "network": {
    "hop_latency_s": 1e-4,                  // lambda_hop
    "link_rate_Bps": 2.5e9,                 // resolved r_link in bytes/s (null = infinite)
    "rate_schedule": [[300.0, 6.25e8]],     // optional [t, rate] steps; rate at hop start is held
    "tensors": 2, "hidden": 8192, "dtype_bytes": 2,
    "cudagraph": {"mode": "full_and_piecewise",   // eager | piecewise | full_decode_only | full_and_piecewise
                  "capture_sizes": [1, 2, 4, 8, 16, 24, 32],   // optional; default = vLLM's list
                  "max_capture_size": null}   // default min(2*max_num_seqs, 512), capped at max_num_batched_tokens
  },
  "engine": {"loop": "vllm"},               // "vllm" (§3.3 A1, default) | "refill_on_events" (pre-amendment sensitivity)
  "long_prompt_tokens": 262144,             // TTFT long-prompt stratum boundary
  "arrivals": [
    {"id": "r0", "t": 0.0, "prompt": 512, "output": 64,
     "prefix": {"id": "sys", "len": 256},   // optional shared prefix (first len tokens)
     "timeout_s": 30.0}                     // optional: cancel at t + timeout_s
  ],
  "clients": {"count": 24, "requests_per_client": 6, "prompt": 512, "output": 128,
              "think_s": 0.5, "start_t": 0.0, "stagger_s": 0.05}   // optional closed loop
}
```

Per-stage time is `tau(b) = T(b)/P` (equal-stage split), or with `stage_split` `tau_s(b) = (layers_s/L)·(T(b) − E) + extras_s`, `E = Σ extras_s` (pp.md §3.3 A7, D31). Batches then also carry `stage_tau`. Hop time is `x(b) = hop_latency_s + wire_bytes(b) / r(t_start)`. Wire bytes are `tensors × rows × hidden × dtype_bytes`, where `rows` comes from the CUDA-graph dispatch: the padded capture size on a graph hit (FULL for uniform decode when the padded size is ≤ `max_num_seqs`, otherwise PIECEWISE up to the max capture size), or the scheduled tokens when eager.

## Trace schema (`pp_trace.v1`, JSONL)

`compare.py` reads these records. The Rust side must emit them, or `compare.adapt_spotlab()` must map its output onto them. One JSON object per line, distinguished by `type`:

| `type` | Field | Needed for |
|---|---|---|
| `meta` | `schema`, `case`, `P`, `Q`, `long_prompt_tokens` | gate |
| | `budgets{max_num_batched_tokens,max_num_scheduled_tokens}` | `--invariants` |
| `request` (one per request) | `id`, `arrival`, `prompt`, `status` (`finished`/`cancelled`/`rejected`), `token_times` (commit time of each output token), `ttft` (`token_times[0] − arrival` or null), `itl` (consecutive `token_times` differences) | gate |
| | `output_target`, `preemptions` | `--invariants` |
| `batch` (one per submitted batch) | `seq` (submission order), `submit_t`, `entries[{req, attempt, start, count}]`, `hops[{boundary, start, end, wire_bytes}]` (one per boundary `0..P−2`), `retire_t` | `--events` |
| | `scheduled_tokens`, `tau`, `compute[[start, end] per stage]`, `hops[].duration` | throughput/occupancy, `--invariants` |
| | `entries[].samples` (entry computes the last known position), `entries[].stale` (output returned after the request was preempted, §3.3 A3), `entries[].kind` | diagnostics |

The reference also emits `rows`, `graph`, `T`, `entries[].new_blocks` and `hops[].rate_Bps` on batches. It writes `sched` records (`admit`, `preempt`, `cancel`, `reject`, `finish`, `empty_slot`) and a `summary`. Batch `seq` numbers count real batches only; empty queue entries appear only as `empty_slot` records. Times are seconds on the simulation clock. Request IDs must match between the two traces.
