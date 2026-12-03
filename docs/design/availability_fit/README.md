# Availability fit scripts (design rev. 3)

These are analysis prototypes for `docs/design/availability.md`. WP A1 ports `t1fit.py` into `tools/env/fit_availability.py`.

- **Input:** `data/raw/skypilot-repo` (the spot-traces clone) and `data/env/fit_*.json`.
- **Run:** from the repo root with `.venvs/tools/bin/python -I`.

| Script | Purpose | Output in `results/` |
|---|---|---|
| `t1fit.py data/raw/skypilot-repo out.json` | T1 spells ("time to observed net recovery": first net drop → first net count increase). Exact tent-kernel tick likelihood with the **analytic** lognormal partial integral (rev. 3; replaces the 64-panel trapezoid), truncated to K ≥ 1, right-censored spells kept. 1,000-replicate nonparametric bootstrap of spell records with parametric refit; 4,000-resample empirical median and mean CIs (completed-only and with censored spells at elapsed length). Per AZ, pooled, 1-node corroboration. Verifies the E1 review claims. About 45 min. | `t1fit.json`, `t1fit.txt` |
| `predcheck.py data results/t1fit.json 300` | Environment-only predictive check per AZ: regime fit at the AZ's own h, a 4-node fleet and windows. Variants: own-AZ vs pooled durations; spells from full only vs all spells; trigger coupled vs design (independent) vs `union`. Rev. 3: in-sample consistency only; it does not validate the trigger or overlap mechanism, and the `union` arm is a flawed prototype kept for reproducibility (see the script header). Extractors guard never-full traces; results unchanged. | `predcheck.json`, `predcheck.txt` |
| `coverage.py data/env/fit_pooled.json results/t1fit.json 2000` | Pool window coverage over the F1/F2 costed window at h = 3/10/30 and scale ×0.5/×1/×2 under the monotone bracket construction. Checks nesting. | `coverage.txt` |
| `trigger_math.py data/env/fit_pooled.json` | Exact Beta integrals: P(no window \| fleet hit) by fleet size, trigger-rate drift with severity mean, turbulent episodes without a trigger. | `trigger_math.txt` |
| `fitwin.py` (rev. 1) | Descriptive only: E1/E2 and availability-probe spell lengths. Its E1 numbers are superseded by T1. | – |
| `plansum.py`, `plansum2.py` (rev. 1) | F1/F2 v3 plan run counts. | – |

**Removed in rev. 2:**
- `overlap.py`: its union test was circular, because it reused E2 delays that already contain extensions (review C1).
- `e1fit.py`: overlapping-bin likelihood, and it dropped censored spells (review minor 1).
