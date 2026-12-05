"""CLI: python -m tools.pp_reference SPEC [SPEC ...] --out FILE.jsonl|DIR"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import load, run_spec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.pp_reference",
                                 description="Run the PP stage-event reference on spec files.")
    ap.add_argument("specs", nargs="+", help="JSON or TOML spec files")
    ap.add_argument("--out", required=True,
                    help="output .jsonl (single spec) or directory (one <stem>.jsonl per spec)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    single = len(args.specs) == 1 and out.suffix == ".jsonl"
    if not single:
        out.mkdir(parents=True, exist_ok=True)
    for s in args.specs:
        sim = run_spec(load(s))
        dest = out if single else out / (Path(s).stem + ".jsonl")
        sim.write(dest)
        summ = sim.summary()
        print(f"{s}: {summ['num_batches']} batches, {summ.get('output_tokens', 0)} output tokens"
              f" -> {dest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
