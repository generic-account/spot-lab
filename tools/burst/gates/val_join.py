"""AISim-consistency gate: join a `val` gate task's IL outputs with the recorded AISim replays.

    python3 -I tools/burst/gates/val_join.py REPO RESULTS STAGE DATA OUT

Joins the new IL side of every request-form (ff, non-benchmark) consistency case with the
recorded AISim replay through the unchanged ff_compare.py, and prints the per-case deltas next
to the recorded ones.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

repo, results, stage, data, out = (Path(a).resolve() for a in sys.argv[1:6])
sys.path.insert(0, str(repo / "tools/burst"))
import validation_recheck_join as J  # noqa: E402

env = dict(os.environ, SPOTLAB_DATA_ROOT=str(stage), SPOTLAB_ROOT=str(repo))
rows = {}
for line in (stage / "cases.tsv").read_text().splitlines():
    kind, rel = line.split("\t")
    if kind != "ff" or "/benchmarks/" in rel:
        continue
    name = rel.removeprefix("data/validation/")
    rec = J.metrics("ff", json.loads((data / "validation" / name / "comparison.json").read_text()))
    il = results / rel / "il"
    if not (il / "summary.json").is_file():
        rows[name] = {"error": "no IL output", "recorded": rec}
        continue
    dst = out / name
    J.link_case(dst, stage / rel, il, data / "validation" / name / "aisim")
    r = subprocess.run([sys.executable, "-I", str(J.VAL / "ff_compare.py"), "join", str(dst)],
                       env=env, capture_output=True, text=True)
    if r.returncode:
        rows[name] = {"error": (r.stderr or r.stdout)[-300:], "recorded": rec}
        continue
    rows[name] = {"now": J.metrics("ff", json.loads((dst / "comparison.json").read_text())), "recorded": rec}

keys = [f"{k}_{q}" for k in ("ttft", "tpot", "e2e") for q in ("mean", "p99")]
(out / "cf-join.json").write_text(json.dumps(rows, indent=1))
for name, r in sorted(rows.items()):
    if "error" in r:
        print(f"ERR  {name}: {r['error'][:120]}")
        continue
    now = max(abs(r["now"][k] or 0) for k in keys)
    rec = max(abs(r["recorded"][k] or 0) for k in keys)
    print(f"{now:9.3f} {rec:9.3f}  {name}")
