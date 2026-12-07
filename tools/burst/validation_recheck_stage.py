#!/usr/bin/env python3
"""Stage the recorded validation cases (data/validation) for a burst recheck.

    python -I tools/burst/validation_recheck_stage.py DATA_DIR STAGE_DIR

Writes STAGE_DIR/data/... (a data root holding only what the recheck needs) and regenerates
every case's configs with the current harness (ff_compare.py / agentx_prepare.py /
bench.py prepare). No simulator runs here. Then:

    burst data put spotlab-validation STAGE_DIR
    burst run ... -- bash tools/burst/validation_recheck.sh

Cases: every data/validation/ff-*/<case> with params.json and comparison.json, except a case
superseded by a `<case>-recheck` sibling; and every benchmark scenario in points.json.
STAGE_DIR/PREFIXES records the two absolute prefixes (stage dir, checkout) that the worker
script rewrites to its own paths. STAGE_DIR/cases.tsv lists the cases: kind, relative dir.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OLD_ROOT = re.compile(r"/home/[^/\"]+/(?:Documents/networks_project|workspace/spot-lab)/")
WORKTREE = re.compile(r"\.claude/worktrees/agent-[0-9a-f]+/")
PATH_KEYS = ("il_model", "provider", "workload", "session_workload", "weka_trace", "spec", "systems")


def rel(value: str) -> str:
    """A recorded absolute path -> a path relative to the checkout / data root (current main)."""
    return WORKTREE.sub("", OLD_ROOT.sub("", value))


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=False, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def main() -> int:
    data, stage = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out = stage / "data"
    if stage.exists() and any(stage.iterdir()):
        raise SystemExit(f"staging directory is not empty: {stage}")
    val = data / "validation"
    env = dict(os.environ, SPOTLAB_DATA_ROOT=str(stage), SPOTLAB_ROOT=str(REPO))
    cases: list[tuple[str, str]] = []

    for item in ("workloads/mooncake-conversation.c131072.jsonl", "workloads/mooncake-conversation.c131072.meta.json",
                 "vendor/eagle3", "vendor/aisim_data_cache"):
        copy(data / item, out / item)

    for tup in sorted(val.glob("ff-*")):
        for sub in ("spec", "workloads"):
            if (tup / sub).is_dir():
                copy(tup / sub, out / "validation" / tup.name / sub)
        for case in sorted(p for p in tup.iterdir() if (p / "params.json").is_file()):
            if not (case / "comparison.json").is_file() or (tup / f"{case.name}-recheck").is_dir():
                continue
            dst = out / "validation" / tup.name / case.name
            dst.mkdir(parents=True)
            params = json.loads((case / "params.json").read_text())
            for key in PATH_KEYS:
                if params.get(key):
                    params[key] = rel(params[key])
            spec = params.get("speculation")
            if spec and spec.get("draft_config"):
                spec["draft_config"] = rel(spec["draft_config"])
            (dst / "params.json").write_text(json.dumps(params, indent=1) + "\n")
            session = (case / "run.toml").is_file()
            tool = "agentx_prepare.py" if session else "ff_compare.py"
            args = [str(dst)] if session else ["prepare", str(dst)]
            subprocess.run([sys.executable, "-I", str(REPO / "tools/validation" / tool), *args],
                           env=env, check=True, stdout=subprocess.DEVNULL)
            cases.append(("session" if session else "ff", str(dst.relative_to(stage))))

    bench = val / "benchmarks"
    copy(bench / "spec", out / "validation/benchmarks/spec")
    for cache in (out / "validation/benchmarks/spec").glob("*.kv.json"):
        info = json.loads(cache.read_text())
        info["spec"] = str(stage / rel(info["spec"]))
        cache.write_text(json.dumps(info, indent=1) + "\n")
    subprocess.run([sys.executable, "-I", str(REPO / "tools/validation/bench/bench.py"), "prepare"],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    for run in sorted((out / "validation/benchmarks/runs").iterdir()):
        cases.append(("session" if (run / "run.toml").is_file() else "ff", str(run.relative_to(stage))))

    (stage / "PREFIXES").write_text(f"{stage}\n{REPO}\n")
    (stage / "cases.tsv").write_text("".join(f"{kind}\t{path}\n" for kind, path in cases))
    print(f"staged {len(cases)} cases under {stage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
