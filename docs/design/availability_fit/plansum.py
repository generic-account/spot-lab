import json, sys
p = json.load(open(sys.argv[1]))
for k in ["n_runs", "n_runs_by_mode", "n_candidates", "n_feasible", "n_after_reduction", "n_headline_only", "budget"]:
    print(k, json.dumps(p.get(k))[:600])
cells = p["cells"]
print("cells", type(cells).__name__, len(cells))
for c in (cells if isinstance(cells, list) else cells.values()):
    print({k: v for k, v in c.items() if k in ("key", "alt", "headline", "axes", "expected_losses", "t_end_s", "n_runs")})
