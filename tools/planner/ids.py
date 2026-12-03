"""Identifiers. Exact mirror of `spotlab::driver::build::manifest::{canonical_json, id_of, rep_seed}`.

The authoritative `run_id` / `candidate_id` / `env_id` are computed in Rust and read back from
`manifest.json` (schemas §5). This module implements the exact same canonical JSON (matching
Rust `serde_json` 1.0.151+ / `zmij` 1.0 float formatting and non-finite -> `null`) and `key_hash`
so planner keys (`planner_key`, `candidate_key`, cell keys) equal Rust's ids for every config.
"""
from __future__ import annotations

import json
import math
from typing import Any

from tools.common.keyhash import key_hash


def _fmt_float(x: float) -> str:
    """Format a float identically to Rust `serde_json` (1.0.151+, `zmij` 1.0):

    * NaN / ±inf -> ``"null"`` (matching `serde_json::json!(f)` -> `Value::Null`).
    * Finite floats: shortest round-trip decimal (`repr(float(x))`, ties-to-even), using fixed
      notation for `dec_exp` in `[-5, 15]` (`1e-5 <= |x| < 1e16`, keeping `.0` for integer
      values and preserving `-0.0`), and scientific notation with explicit `+`/`-` and no
      exponent zero-padding outside that range (e.g. `1e+16`, `9.9e-6`, `5e-324`).
    """
    if not math.isfinite(x):
        return "null"
    r = repr(float(x))
    if "e" not in r:
        return r
    m, e_str = r.split("e")
    e = int(e_str)
    if m.endswith(".0"):
        m = m[:-2]
    if e == -5:
        neg = m.startswith("-")
        digits = m.lstrip("-").replace(".", "")
        return ("-" if neg else "") + "0.0000" + digits
    sign = "+" if e >= 0 else "-"
    return f"{m}e{sign}{abs(e)}"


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
