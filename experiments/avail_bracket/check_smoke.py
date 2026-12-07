"""Validate the 12 planned, completed Stage 1 smoke runs and their paired output."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

from tools.common.outputs_schema import read_jsonl, validate_run_dir
from tools.planner.runner import load_plan, read_index


def check(runs, plan):
    lines = load_plan(plan)
    index = read_index(runs)
    assert len(lines) == len(index) == 12
    stream = set()
    total = Counter()
    for line in lines:
        key = line["planner_key"]
        entry = index[key]
        assert entry["status"] == "ok", entry
        assert not entry.get("warning"), entry
        run = runs / entry["dir"]
        errors = validate_run_dir(run)
        assert not errors, (key, errors)
        summary = json.loads((run / "summary.json").read_text())
        assert summary["window"] == [3600.0, 46800.0], key
        items = summary["subwindows"]["items"]
        assert [(item["t0_s"], item["t1_s"]) for item in items] == [
            (3600.0, 25200.0), (25200.0, 46800.0)
        ], key
        assert "aggregated" in summary["fleet_mix"], key
        digest = summary["event_stream"]
        assert digest["n_events"] > 0 and digest["cutoff_s"] == 46800.0, key
        stream.add((digest["version"], digest["cutoff_s"], digest["n_events"], digest["sha256"]))
        scale = line["meta"]["availability_scale"]
        assert ("availability" in summary) == (scale > 0), key
        counts = Counter()
        for event in read_jsonl(run / "instance_events.jsonl"):
            details = event.get("details") or {}
            kind = event["kind"]
            if kind == "pool_event" and details.get("window", {}).get("outcome") == "opened":
                counts["opened_windows"] += 1
            elif kind == "launch_unavailable" and details["reason"] == "window":
                assert math.isclose(details["retry_at_s"] - event["t_s"], 180.0, abs_tol=1e-8), key
                counts["refusals_with_180s_probe"] += 1
            elif kind == "opf_note":
                counts[details["note"]] += 1
        if scale == 0:
            assert not counts["opened_windows"] and not counts["refusals_with_180s_probe"], key
        total.update(counts)
        print(f"{key} V{scale:g} {dict(sorted(counts.items()))}")
    assert len(stream) == 1, stream
    print(f"12 validated runs, shared event stream {next(iter(stream))}, exercised {dict(sorted(total.items()))}")
    assert all(total[k] > 0 for k in ("opened_windows", "refusals_with_180s_probe", "recovery", "rebalance")), total


if __name__ == "__main__":
    check(*(Path(arg) for arg in sys.argv[1:]))
