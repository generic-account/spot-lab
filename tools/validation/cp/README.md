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

The grid uses binary token lengths and reserves one generated token per
request. It includes all candidate decode cells, single-sequence cold and
warm prefill cells, and each warm case paired with every shared decode cell.
Mixed cells account for each request's complete resident KV rounded to its
own scheduler block. Maxima may lie outside the powers-of-two timing grid.
Record this manifest alongside the logs before the session.

On an existing p5.48xlarge machine with vLLM 0.32.0, run each side in its own
new evidence directory. Stop the first server before starting the second.

```bash
tools/validation/cp/m1_launch_p5.sh 1 evidence-dcp1
tools/validation/cp/m1_launch_p5.sh 2 evidence-dcp2
```

The script binds to localhost and records the engine invocation and combined
output. Debug logging captures `num_gpu_blocks` through
`LoggingStatLogger.log_engine_initialized`. Retain the backend and KV-size
messages and the SHA-256 written on exit. The future timing harness must
prime the specified prefixes, hold the listed decode/prefill composition, and
record the scheduler passes. Use the same 8,192-token chunk budget on both
sides. Prefills exceeding that budget span multiple passes, and mixed passes
share the budget with the decode requests. The launch script provides the
server and launch evidence for that session.
