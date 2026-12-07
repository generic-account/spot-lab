# Burst gates

Correctness and performance gates that run on burst workers (Colab or GCE; `docs/burst.md`).
The local box only builds with `cargo check`; suites and callgrind runs go here.

| Grid | Tasks | Time (one worker) | Use |
|---|---|---|---|
| `quick.toml` | suite, then callgrind on `ff_q`, `lh_q` | ~15–20 min | default gate for a change |
| `qperf.toml` | callgrind on `ff_q`, `lh_q` | ~5–8 min | perf probe while iterating |
| `final.toml` | suite; AISim consistency (`val`) | ~30 min on 2 workers | before calling main done |
| `full.toml` | suite; callgrind `ff_2h`, `lh_2h`; `val` | ~40 min on 2–3 workers | full-size perf numbers |

```bash
bash tools/burst/stamp.sh --allow-dirty
burst sweep tools/burst/gates/quick.toml --workers 1 --max-hours 1 --label <x> --queue   # or --backend gce
burst collect <run-id> --outputs      # ~/logs/burst/<run-id>/tasks/t000N/{log.txt,out/}
```

- **Perf:** `out/perf/summary.txt` has callgrind instruction counts (Ir) and simulated end time per
  workload. Ir does not depend on the machine, so Colab and GCE numbers compare directly; wall-clock
  numbers do not. Compare against a baseline of the parent commit; the simulated end time must not move
  for a behaviour-preserving change.
- **`ff_q` / `lh_q`** are the 2 h workloads cut to a 10 min warm-up and 10 min window (`lh_q` still runs
  to ~4800 s simulated because of its tail).
- **AISim consistency (`val`):** extract `out/il.tar.gz` into a directory, stage the recorded cases with
  `tools/burst/validation_recheck_stage.py data <stage>`, then
  `python -I tools/burst/gates/val_join.py . <extract> <stage> data <out>`. Each line shows the largest
  absolute delta (%) now and as recorded; compare with the previous run's output.
- One burst run in flight per agent; Colab allows 3 sessions at once.
