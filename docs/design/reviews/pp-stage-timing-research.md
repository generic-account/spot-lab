# PP per-stage timing: how far off is the equal-stage split? (research, Dec 5)

Read-only research on Llama-3.1-70B BF16, L40S, TP1, using the pinned AISim (vLLM 0.32.0 spec). The numbers come from AISim's `mixed_step_breakdown_per_op` and are measured unless marked *inferred*. The probe scripts were kept in the orchestrator scratchpad and not committed.

## Findings
- **What the equal split gets right.** τ = T(b)/P preserves the sum of stage times, so a lone request's TTFT and TPOT are exact. It overestimates steady-state pipelined throughput, which runs at 1/max τ_s, and underestimates cost per token by the same ratio.
- **Why the stages are unequal.**
  - AISim composes step time from per-layer ops times the layer count, plus one embedding op (negligible, 0.003–0.2 ms) and one logits GEMM, i.e. lm_head. The lm_head is about 3.19 ms, bandwidth-bound, from a "silicon" source. That is 0.06–1.6% of T(b).
  - There is no sampling op. Sampling is *inferred* at 0.1–0.5 ms, analytic.
  - There is no per-stage notion. pp>1 only adds a P2P term.
- **Equal split is optimistic by max/mean − 1:**

  | P (layers per stage) | decode b=1 | decode b=128 | prefill 8192 |
  |---|---|---|---|
  | 4 (20 each) | 4.5% | 2.5% | 0.2% |
  | 5 (16 each) | 6.0% | 3.4% | 0.3% |
  | 6 (13,13,13,14,14,13) | 5.5% | 4.1% | 4.9% |
  | 8 (10 each) | 11% | 5.9% | 0.4% |
  | 16 (5 each) | 24% | 12.6% | 0.9% |

  - The worst case, small-batch decode at high P, is exactly where cheap 1-GPU spot shapes sit.
  - For P that does not divide L, vLLM's default `get_pp_indices` split adds a batch-independent error of about 5%. The default never gives the last stage the remainder layers, and the last stage also carries lm_head.
- **lm_head pricing in the mixed step.** AISim's mixed-step path prices lm_head at x = 1, not per row. At b=128 this is about 7% low on lm_head alone (0.24 ms), which is minor.

## Proposal (adopted as the next PP timing step)
- **Stage time.** τ_s(b) = (n_s/L)·(T(b) − E) + e_s, where e_0 = embedding, e_last = lm_head (+ sampling, labeled analytic if included) and Σ e_s = E.
  - Σ τ_s = T(b) exactly, so the pp=1 consistency and §8 item 2 decomposition are preserved.
  - Setting the extras to zero recovers the equal split, so the deterministic gates still apply.
- **Data source.** E, e_0 and e_last come from one AISim per-op call per tuple (`*_embedding`, `*_logits_gemm`). No fitting.
- **Plumbing.**
  - The planner emits `stage_layers` plus the extras.
  - Rust uses the stage-time vector instead of T/P.
  - The reference model uses the same vector.
- **Limits.**
  - Hybrid or heterogeneous layer stacks (DeepSeek-V4, GDN) break the uniform per-layer share and would need per-layer op lists.
  - Sampling and CPU/launch overheads are outside AISim.

## Side observations to follow up
- AISim prints `resolve_attention_lane_order: no entry for sm_version=89 in 'vllm'/'0.24.0'` for L40S. The attention lane order falls back to something else. Attention is up to about 40% of T at b=128. Check this with whoever owns calibration.
- A balanced `VLLM_PP_LAYER_PARTITION` (fewer layers on the last stage) is a real vLLM option and could be a labeled sensitivity. The default split stays the headline.
