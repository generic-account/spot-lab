"""The F1/F2 v3 research reader (analysis/research/f1f2_v3_brief/common.py) selects runs as the
ledger does: sizing probes outside the main plan are excluded by default (cleanup B9)."""
import json

import pandas as pd

from analysis.research.f1f2_v3_brief import common as C

SUMMARY = {"bill": {"total": 1.0}, "n_counted": 1, "window": [0.0, 10.0], "hist": {}}


def _runs(tmp_path):
    runs, plan = tmp_path / "runs", tmp_path / "plan"
    plan.mkdir()
    main = {"stage": "failure_free", "cell": "main"}
    entries = [
        {"dir": "m", "planner_key": "m", "status": "ok", "meta": main},
        # an N_min - 1 probe: not a candidate
        {"dir": "p", "planner_key": "p", "status": "ok", "meta": {"stage": "sizing", "n": 2}},
        # a probe that coincides with a main-plan run: kept, with the main plan's meta
        {"dir": "c", "planner_key": "c", "status": "ok", "meta": {"stage": "sizing", "n": 3}},
    ]
    for e in entries:
        (runs / e["dir"]).mkdir(parents=True)
        (runs / e["dir"] / "summary.json").write_text(json.dumps(SUMMARY))
    (runs / "index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    (plan / "plan.jsonl").write_text("".join(json.dumps({"planner_key": k, "status": "planned", "meta": dict(main, cell=k, candidate_key="k")}) + "\n"
                                             for k in ("m", "c")))
    cols = ["aggregated_gpu", "aggregated_gpus_per_instance", "aggregated_replicas_per_instance",
            "aggregated_instances", "aggregated_gpus_total", "aggregated_on_demand_usd_per_hour",
            "aggregated_kv_tokens_per_replica", "aggregated_measured_frac", "aggregated_max_num_seqs",
            "aggregated_shape_key", "n_min_interactive", "n_min_relaxed", "headroom_labels", "fleet_n"]
    cand = pd.DataFrame([dict({c: None for c in cols}, candidate_key="k", aggregated_gpu="h100_sxm")])
    cand.to_parquet(plan / "candidates.parquet")
    return runs, plan


def test_load_runs_excludes_sizing_probes_outside_the_main_plan(tmp_path):
    runs, plan = _runs(tmp_path)
    df = C.load_runs(runs, plan)
    assert sorted(df["run"]) == ["c", "m"]
    assert dict(zip(df["run"], df["cell"])) == {"c": "c", "m": "m"}  # main-plan meta, not the probe's
    assert sorted(C.load_runs(runs, plan, include_sizing=True)["run"]) == ["c", "m", "p"]
