# AISim A4 impact

A4 fixes an integration bug in how the pinned AISim mixed pass composes fused MLA modules. It uses the same calibrated tables. The prefill module sees the prefill rows, and the decode module sees the decode rows and their KV. The projection GEMMs and BMMs inside each module remain fused in the lookup.

H200 SXM, vLLM 0.32.0, TP8/EP8, DCP1, one cold 2,048-token prefill and 32 decode rows. Values are milliseconds per mixed step. A1 times come from the pinned runtime probe with `aisim-data@c231f32b`. A4 times below are a replay of the A4 pass selection and lookup shapes using the pinned calibrated op evaluator.

| Per-row decode KV | Kimi-K2.5 A1 | Kimi-K2.5 A4 | DeepSeek-V3 A1 | DeepSeek-V3 A4 |
|---:|---:|---:|---:|---:|
| 1,024 | 112.61724 | 116.39960 | 124.62402 | 128.72503 |
| 16,384 | 112.61724 | 124.37840 | 124.62402 | 134.18453 |
| 65,536 | 112.61724 | 151.68810 | 124.62402 | 151.64883 |
| 262,144 | 112.61724 | 250.56448 | 124.62402 | 225.19086 |

`mla_module_split_projection` is the residual from charging the fused module's projection weight reads once per phase. The batch-32 generation-module lookup at the smallest measured KV key (2) bounds the excess at **3.0744 ms** for Kimi and **3.4709 ms** for DeepSeek-V3, up to 2.64% and 2.70% of the corresponding mixed step in this probe. These are bounds from the fused table, not isolated projection measurements.

The Rust gate uses the exact pre-A4 spec bytes in `spotlab/tests/fixtures/cp_a4`. It checks phase identity, Llama control bits, monotonic mixed latency, the SDK op ledger, and the flagged row dispatch. `tools/validation/cp/mix_routing_probe.py` runs the equivalent aggregate probe against an A4 Python wheel and uses the same pinned baseline.

For row-aware timing, the model uses prefill-bucket membership as the proxy for an unfinished prompt and preserves the input order within each scheduler bucket before vLLM's misplaced-slot reorder. An empty rank supplies two empty lists. The flagged decode module requires the fused table. For ambiguous cold short batches AISim uses the integer mean of the row lengths. S1-DP supplies exact aggregate sums and collects per-rank counts across each pricer call. S1-R owns the SpotLab counter interface and manifest provenance.
