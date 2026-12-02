# f1f2-dense-h100: long-horizon + failure-free sweep (F1 break-even map, F2 regret)

Copied to `data/runs/f1f2-dense-h100/README.md`. Spec: `experiments/f1f2_dense_h100.toml`. Design and budget: `experiments/f1f2_dense_h100.design.md`.

## Included

- **Setup:** Llama-3.1-70B BF16, vLLM 0.32.0, AISim-priced. Specs are in `data/timing/specs`, and every run's manifest says `timing_model = aisim`.
- **Fleet:** p5.48xlarge, TP4, replicas {8, 12, 16}.
- **Spot fraction:** {1.0, 0.5}, with policies drain@kill, drain@notice, replay@kill, replay@notice and OPF with 1 spot standby.
- **All-on-demand line:** failure-free only, one per fleet; the estimators substitute it into the long-horizon cells.
- **Hazards:** h ∈ {3, 10, 30} per instance-day, pooled regime fit.
- **Seeds:** 2 selection + 2 held-out.
- **Horizon:** 12 costed hours after 1 h of warm-up.
- **Workload:** Mooncake conversation, splice `copies = "auto"`.
- **Runs:** 33 candidates, 492 runs (132 failure-free + 360 long-horizon).

## Excluded

- **Event-conditioned and first-order cells.** The review found an EC refund over-credit and an EC victim-composition bug, which are being fixed. As a result there are no hazards ≤ 1/day and no F5 overlap band.
- **TP8.** It is dominated failure-free: the pilot gave Q 0.989 vs 0.998 at the same cost.
- **Not attempted:** the burstiness axis, robustness (F7), and per-AZ shapes.

## Caveat

The arch §6.3 thresholds (≥ 10 + 10 seeds, ≥ 20 regime cycles, ≥ 30 losses) are **not** met: there are 3.9 cycles per run and 2 + 2 seeds. Every estimate is a pilot-grade direct estimate with wide CIs, and the long-horizon table flags it as such.

## Layout

- `plan/`: the planner output.
- `runs/`: run directories plus `index.jsonl`.
- `run.log`: the runner log.

Report with:

```
python -m analysis report runs --slo interactive --q-min 0.95
```
