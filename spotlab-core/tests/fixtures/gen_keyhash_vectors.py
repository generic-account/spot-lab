"""Regenerate keyhash_vectors.json from tools/common/keyhash.py (the Python reference).

Run from the repo root:  python3 spotlab-core/tests/fixtures/gen_keyhash_vectors.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.common.keyhash import key_hash, keyed_uniform  # noqa: E402

CASES = [
    (0, []),
    (2**64 - 1, []),
    (2**64 - 1, [2**64 - 1]),
    (12345, ["rep", 0]),
    (12345, ["rep", 19]),
    (9, ["ev", "p5.48xlarge|us-east-1a|spot", 0]),
    (9, ["ev", "p5.48xlarge|us-east-1a|spot", 1]),
    (77, ["notice_zero", "g6e.xlarge|us-east-1b|on_demand", "standby:decode", 2, 2**63 + 5]),
    (77, ["launch", "g7e.2xlarge|us-east-1a|spot", "active:prefill", 0, 3]),
    (0, ["ns", "mooncake", 4, ""]),
    (5, ["b", 2**53 + 1, 7]),
    (5, ["été", "漢字", "\U0001F600"]),
    (31, [0, "0", 0]),
    (1 << 40, ["splice", 3]),
    # availability.md §3.8: trigger, shock-coupled trigger, on-demand-in-spot-window families.
    (42, ["unavail_trigger", "p5.48xlarge|us-east-1a|spot", 7]),
    (42, ["unavail_trigger", "@shock", 2**63 + 5]),
    (42, ["od_in_window", "p5.48xlarge|us-east-1a|on_demand", "active:aggregated", 0, 2]),
]

out = []
for seed, parts in CASES:
    out.append({
        "seed": seed,
        "parts": [{"u": p} if isinstance(p, int) else {"s": p} for p in parts],
        "key_hash": "0x%016x" % key_hash(seed, parts),
        "keyed_uniform": keyed_uniform(seed, parts),
    })
path = pathlib.Path(__file__).with_name("keyhash_vectors.json")
path.write_text(
    json.dumps({"source": "tools/common/keyhash.py", "vectors": out}, indent=1, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(f"wrote {len(out)} vectors to {path}")
