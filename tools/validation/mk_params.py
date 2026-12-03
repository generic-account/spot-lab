#!/usr/bin/env python3
"""Write one failure-free run directory's ``params.json`` from a base JSON plus
overrides, then run ``ff_compare.py prepare`` on it.

    python -I tools/validation/mk_params.py BASE.json RUN_DIR key=value ...

Values are parsed as JSON when possible (``replicas=8``, ``t_end_s=null``),
otherwise kept as strings. ``ff_compare.py`` resolves relative input paths in
the resulting ``params.json`` when preparing the run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    base, run, *kvs = sys.argv[1:]
    p = json.loads(Path(base).read_text())
    for kv in kvs:
        k, v = kv.split("=", 1)
        try:
            p[k] = json.loads(v)
        except json.JSONDecodeError:
            p[k] = v
    if p.get("time_scale") in (None, 1, 1.0):
        p.pop("time_scale", None)
    run_dir = Path(run)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "params.json").write_text(json.dumps(p, indent=1) + "\n")
    here = Path(__file__).resolve().parent
    return subprocess.call([sys.executable, "-I", str(here / "ff_compare.py"), "prepare", str(run_dir)])


if __name__ == "__main__":
    sys.exit(main())
