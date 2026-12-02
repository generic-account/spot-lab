"""Identifiers. Mirrors `spotlab::driver::build::{canonical_json, id_of, rep_seed}`.

The authoritative `run_id` / `candidate_id` / `env_id` are computed in Rust and read back from
`manifest.json` (schemas §5). The planner computes the same formula on the tables it writes,
for its own keys (`planner_key`, `candidate_key`, cell keys); they coincide with Rust's ids
whenever this float formatting matches serde_json's (true for the values the planner writes;
`tests` and the runner cross-check `candidate_id`).
"""
from __future__ import annotations

import json
import math
from typing import Any

from tools.common.keyhash import key_hash


def _fmt_float(x: float) -> str:
    if not math.isfinite(x):
        raise ValueError("non-finite float in a config")
    r = repr(float(x))
    if "e" in r:  # serde_json/ryu: "1e-5", "1.5e16" (no zero padding, no '+')
        m, e = r.split("e")
        e = int(e)
        if m.endswith(".0"):
            m = m[:-2]
        return f"{m}e{e}"
    return r


def canonical_json(v: Any) -> str:
    """Sorted-key compact JSON (serde_json's `Value::to_string` with a BTreeMap)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _fmt_float(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(canonical_json(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(json.dumps(str(k), ensure_ascii=False) + ":" + canonical_json(v[k]) for k in sorted(v)) + "}"
    if v is None:
        raise ValueError("TOML has no null")
    raise TypeError(type(v))


def id_of(v: Any) -> str:
    return f"{key_hash(0, [canonical_json(v)]):016x}"


def rep_seed(seed_base: int, rep: int) -> int:
    """schemas §0.5: rep_seed = key_hash(seed_base, ["rep", U(i)])."""
    return key_hash(seed_base, ["rep", rep])


def split_of(rep: int, n_selection: int) -> str:
    return "selection" if rep < n_selection else "heldout"
