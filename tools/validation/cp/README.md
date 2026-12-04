# Slice-1 DCP preparation

[Design rev. 4](../../../docs/design/cp.md) defines the support matrix and the
M1 timing gate. Keep a separate launch log for each DCP size.

## Model input

The Qwen IL input follows the pinned Qwen3-MoE configuration and uses the
repository's single-stream approximation for FP8 weight bytes. TP8 stores
one BF16 K head and one BF16 V head on each rank, so a stored token takes
`94 × 2 × 128 × 2 = 48,128` bytes per rank at either DCP size. The IL model
counts all four logical KV heads, for 192,512 bytes per token.

A CPU-only check with the pinned AISim environment used the Qwen config's
architecture and FP8 metadata in a local config, with vLLM 0.32.0, H100,
TP8/EP8, and BF16 KV. AISim's `estimate_num_gpu_blocks` diagnostics reported
`kv_size_per_token_bytes` of 48,128 at DCP1 and 24,064 at DCP2. That field
counts bytes per logical token after striping, so it must be multiplied by
DCP size to recover the bytes per physically stored token. This check covers
KV geometry. Kimi-K2.5 remains excluded in the support matrix pending G-KIMI.

## M1 on p5.48xlarge

Generate the evidence manifest once S1-K provides the integer pool block
counts for the two p5 tuples. Supply each tuple's block count directly.

```bash
python -I tools/validation/cp/m1_grid.py \
  --dcp1-blocks "$DCP1_BLOCKS" --dcp2-blocks "$DCP2_BLOCKS" --output m1-grid.json
```

The manifest records binary decode KV lengths of 1, 32, 128 and 250 times
1,024 tokens. The last length is `250 * 1024 = 256000`. Each request reserves
one generated token. vLLM's block pool reserves block 0 as the null block, so
admission checks and decode maxima use `usable_blocks = kv_blocks - 1`.
Keep the reported pool count for the V-CAP comparison. Maxima can fall outside
the powers-of-two timing grid.

For each warm prefix and prefill length, the grid selects the largest candidate
decode length that fits with that warm prefill on both DCP sizes, once per
decode batch size. It omits the pairing if no length fits both sides. Each
request's full resident KV is rounded separately to its scheduler block.

Prefix caching stays enabled. Give each request a unique random token prefix
that differs within the first cacheable block, except when deliberately
reusing the primed prefix for a warm prefill. Prime that prefix before measuring,
keep it resident through the mixed passes, and verify the expected cache hit.
If it is evicted between trials, prime it again before taking another sample.

Keep the manifest with the launch logs. Its planning estimate budgets 45 min
to load each tuple, an average of 40 s per shared cell per tuple including
priming and sampling, and 10 min for session overhead. The maximum is 55 cells
per tuple (24 decode, 7 cold/warm and 24 mixed), or about 173 min for the pair.
This estimate assumes staged weights and counts shared timing cells. Run
capacity probes within the session overhead.

On an existing p5.48xlarge machine with vLLM 0.32.0, run each side in its own
new evidence directory. Stop the first server before starting the second.

```bash
tools/validation/cp/m1_launch_p5.sh 1 evidence-dcp1
tools/validation/cp/m1_launch_p5.sh 2 evidence-dcp2
```

The script checks the instance type using IMDSv2 and requires eight H100 80 GB
GPUs with no active compute processes and at most 256 MiB used per GPU.
It binds to `127.0.0.1:8000` and polls `/health` before reporting readiness.
Run the timing harness from another shell after readiness. The default load
deadline is 45 min (`M1_READY_TIMEOUT_SECONDS`). The overall watchdog covers
loading and serving for up to 85 min (`M1_OVERALL_TIMEOUT_SECONDS`).
Both overrides take integer seconds.

`launch.log` records the IMDS type, `nvidia-smi -L`, the driver and CUDA
versions from `nvidia-smi`, the invocation, and combined server output. At INFO,
`--aggregate-engine-logging` enables
`AggregatedLoggingStatLogger.log_engine_initialized`, which emits
`after num_gpu_blocks is: N`. Retain the KV-size and selected backend messages,
the backend's `Using FlashAttention version ...` line, the launcher’s resolved
`dcp_q_replicate` engine-args line, and the SHA-256 written on exit.

SpotLab V-CAP configs must match the launch's `max_num_seqs=33` and
`max_num_batched_tokens=8192` because both affect memory profiling. The timing
harness must hold the listed decode/prefill composition and record scheduler
passes. Prefills exceeding the 8,192-token budget span multiple passes, and
mixed passes share that budget with the decode requests.

## Mixed-step routing probe (cp.md §4.3 C1, OQ 13)

`mix_routing_probe.py` makes a few dozen step-time queries in one process
through the pinned AISim's `ForwardPassMetrics` path, which `AisimPricer`
also uses. It shows whether a mixed prefill+decode step responds to decode KV.
The MLA models are Kimi-K2.5 and DeepSeek-V3; Llama-3.1-70B is the GQA control.

```bash
AICONFIGURATOR_SYSTEMS_PATH=data/vendor/aisim_data_cache/systems/<local-...> \
AISIM_DATA_OFFLINE=1 .venvs/aisim/bin/python tools/validation/cp/mix_routing_probe.py
```

At the pin, both MLA models' mixed steps are constant across decode context
1k–256k, and the GQA control's rises 98%. S1-A4 turns these cells into its
regression test.

## S1-T1 FA-MLA source expectations

`mla_expectations.toml` is the shared audit fixture for S1-A4 partition and
head-correction tests and S1-T2 V-OPS. It covers Kimi TP8 on SM90, BF16 KV,
DCP1 and DCP2, interleave 1, PCP off, and NCCL gathers. Paths in `source`
entries refer to the pinned vLLM or AISim checkout, or the SpotLab repo for
`tools/` paths. Both the row cases and the chunk cases inherit their section's
citations.

For partition cases, `input` is the vLLM input-batch slot order before reorder.
Each row gives scheduled tokens, computed tokens, and prompt tokens.
`mqa_rows` and `mqa_tokens` describe the MQA prefix of `reordered`. The two
M4 inputs have identical aggregates and different MQA boundaries. Keep their
order when testing A4 and its memo key. The separate misplaced-slot case
exercises vLLM's swap behavior when the input needs reordering.

In `decode.ops`, shapes are whole buffers for collectives and input or
output tensors for the compute operations. `N` counts scheduled MQA query
tokens. The LSE gather uses two AISim half slots per FP32 value. The context
module stays at local heads and uses `isl + prefix` with a prefix correction.
The generation minimum was checked in the pinned H200 Parquet shard by
filtering BF16 `FLASH_ATTN_MLA` rows and taking the minimum of `isl + step`,
the loaded sequence-length axis.

`chunks.cases` records single-request cached context on the MHA path. The
logical chunk count is the length of `logical_chunk_tokens`. Ragged batches
use the source planner's per-request padding and packing. The deviation list
compares against pinned AISim before A4. The earlier audit's FLASHMLA
thresholds apply to that alternate backend. See
[the FA-MLA design](../../../docs/design/cp.md#43-mla-flash_attn_mla-under-dcp-the-slice-1-graph-patch-a4-and-the-approximations)
for the active backend and A4 scope.
