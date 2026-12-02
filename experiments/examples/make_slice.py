"""Writes the Mooncake slice used by `ff_tiny.toml` (requests with arrival_s < 120 s).

    python experiments/examples/make_slice.py <data_root>/data/workloads/mooncake-conversation.c131072
"""
import json
import sys
from pathlib import Path

CUT_S = 120.0


def main(src_stem: str) -> None:
    src = Path(src_stem)
    meta = json.loads(src.with_name(src.name + ".meta.json").read_text())
    lines = [l for l in src.with_name(src.name + ".jsonl").read_text().splitlines(keepends=True)
             if json.loads(l)["arrival_s"] < CUT_S]
    out = Path(__file__).parent / "data" / "mooncake-conversation-slice120.c131072"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name(out.name + ".jsonl").write_text("".join(lines))
    n = len(lines)
    meta["source"] = f"mooncake-conversation (slice: arrival_s < {CUT_S:g} of the c131072 adapter output)"
    meta["counts"] = {"units_in": n, "units_out": n, "requests_in": n, "requests_out": n}
    meta["duration_s"] = CUT_S
    out.with_name(out.name + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{n} requests -> {out}.jsonl")


if __name__ == "__main__":
    main(sys.argv[1])
