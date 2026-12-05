# F1/F2 v3 research brief (exploratory)

Exploratory scripts and the brief from the F1/F2 v3 partial-results analysis (2026-12-03). They read legacy summary.json data and are a reference for the chart catalogue, not production figure code (see analysis/figures).

**The F1/F2 numbers here (0.40× / 0.64× break-even, 1.10–2.45× premiums) are exploratory.** The results audit (docs/design/reviews/results-audit-dec5.md, blocker 1) found that `phase2.py` picks winners on whichever runs finished, pooling selection and held-out reps, and that its same-rep F2 selects and evaluates on one draw. Its outputs carry `evidence = exploratory`. The official path is `python -m analysis report <runs> --plan <plan> --out <dir>`; recomputed numbers are in docs/design/reviews/results-audit-fixes.md.
