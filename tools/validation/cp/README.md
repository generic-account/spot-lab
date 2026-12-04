# Slice-1 DCP preparation

[CP design rev. 8.1](../../../docs/design/cp.md) §8 defines the M1 gate.
[MLA audit](../../../docs/design/cp_mla_audit.md) describes the Kimi kernels
and the launch evidence to retain. The existing `m1_launch_p5.sh` is the
earlier Qwen/p5 launch helper.

## Generate the CPU-only grid

```bash
python3 -I tools/validation/cp/m1_grid.py --output m1-grid.json
```

The grid binds Kimi-K2.5 on p5en at TP8/EP8 with DCP1 and DCP2, four warm-up
steps and 16 measured steps. It picks a 32,768-token scheduler budget to fit
the 16k prefills unchunked and retains the 33-sequence limit. The 250k decode
length uses 256,000 tokens. The mixed cells use a 32k decode length at each
shared decode batch size for that length. Their ordinary warm row uses 2k
new tokens on 32k cached tokens. The decode-path variants use the specified
128-token warm extend, with and without the specified 2k cold prefill. The
separate cold-short ordering probe in §4.3 remains an S1-T1 input.

`m1_grid.v1` lists starting KV lengths as `decode` and ordered
`[cached prefix, new tokens]` rows as `prefills`. Every cell has a stable ID
within the grid file, per-width feasibility reasons, and a classification.
Only `shared` cells are required timing cells. Ragged rows link to their
uniform control and carry the expected per-width stripe sums for every
measured step. At 250k, the shared decode batches are 1 and 2, while 5 is a
DCP2 capacity maximum. The 64k cold prefill is conditional on the token budget.

## S1-F2 launch and evidence

Run only after the owner releases the GPU budget. On the provisioned
p5en.48xlarge, verify IMDS instance type, eight free H200 GPUs, and the
pinned vLLM installation. Preserve these checks in the launch evidence and
capture the complete stdout and stderr of each invocation separately.

```bash
python3 -I -u tools/validation/cp/m1_benchmark.py \
  --grid m1-grid.json --dcp 1 --output evidence-dcp1 > launch-dcp1.log 2>&1
python3 -I -u tools/validation/cp/m1_benchmark.py \
  --grid m1-grid.json --dcp 2 --output evidence-dcp2 > launch-dcp2.log 2>&1
```

Each launch copies the exact grid bytes, dumps `effective_config.json`, and
writes `cells.jsonl` with observed blocks, per-step scheduler rows, timing
samples and cache hits. `--config-only` stops after launch and the dump.
Keep launch logs for the loaded snapshot, KV-size line, attention/FA choices,
and the humming WNA16 expert implementation. The dump records the engine's
pinned revision and the loaded HF config commit when exposed by vLLM.

Decode setup primes reusable full blocks and starts all decode rows in one
setup pass. Fresh one-token-output prefill requests enter every warm-up and
measured step. Samples are synchronous offline engine-step wall time in
milliseconds. Setup, priming and submission are outside the timed region.
Scheduler rows are actual `[past, new]` values keyed by internal request ID.
The optional `attention_split` field is null when worker debug partition
metadata is unavailable. Preserve worker partition evidence if the session
provides it.

## S1-F3 and S1-E interfaces

Use `Limits.from_dump` and `feasibility` to recheck the original grid against
both observed configurations. Keep a planned shared cell required even if
the observed limits reject it. Use the measured scheduler rows to verify
each ragged control pair and compare the raw measured samples with
predictions from the corresponding exact tuple. The
`m1_record.schema.json` schema covers one ordered baseline/candidate pair.
Validate the cross-field identity and gate rules in §8 before registering
the record hash on both rows.

S1-E can reuse each cell's starting KV and prefill rows as fixture inputs.
At measured step index `w + i`, a decode row uses one new token with
`k + w + i - 1` past tokens. The M1 mixed cell with the added 2k cold row
does not exercise the separate cold-short arrival-order probe. Use the
S1-T1 outcome for the cold-short partition expectations in S1-E.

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
