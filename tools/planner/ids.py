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

from tools.common.files import sha256_file, trace_sidecar_path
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
    return _canonical_json(v, legacy_null=False)


def _canonical_json(v: Any, *, legacy_null: bool) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _fmt_float(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_canonical_json(x, legacy_null=legacy_null) for x in v) + "]"
    if isinstance(v, dict):
        fields = (
            json.dumps(str(k), ensure_ascii=False) + ":" + _canonical_json(v[k], legacy_null=legacy_null)
            for k in sorted(v)
        )
        return "{" + ",".join(fields) + "}"
    if v is None:
        if legacy_null:
            return "null"
        raise ValueError("TOML has no null")
    raise TypeError(type(v))


def id_of(v: Any) -> str:
    # Decoded run.v2 projections carry legacy non-finite TOML floats as JSON null.
    legacy_null = isinstance(v, dict) and v.get("schema") == "run.v2"
    return f"{key_hash(0, [_canonical_json(v, legacy_null=legacy_null)]):016x}"


def rep_seed(seed_base: int, rep: int) -> int:
    """schemas §0.5: rep_seed = key_hash(seed_base, ["rep", U(i)])."""
    return key_hash(seed_base, ["rep", rep])


def split_of(rep: int, n_selection: int) -> str:
    return "selection" if rep < n_selection else "heldout"


def input_path(value):
    """Read a run.v2 path or the path of a run.v3 InputRef."""
    return value["path"] if isinstance(value, dict) else value


def content_id(path, kind: str) -> str:
    """Compute the framed content ID of an input (pricing-providers §4.0.1)."""
    import hashlib
    import stat
    from pathlib import Path

    def file_hash(file: Path) -> str:
        if not stat.S_ISREG(file.stat().st_mode):
            raise ValueError(f"input_not_regular: {file}")
        return sha256_file(file)

    path = Path(path)
    if kind == "file":
        return file_hash(path)
    if kind == "file+sidecar":
        sidecar = path.with_name(trace_sidecar_path(path.name))
        frame = f"spotlab.inputref.v1\nfile\0{file_hash(path)}\nsidecar\0{file_hash(sidecar)}\n"
        return hashlib.sha256(frame.encode("utf-8")).hexdigest()
    if kind != "dir":
        raise ValueError(f"unknown input kind {kind!r}")

    def walk(node: Path):
        relative = node.relative_to(path).as_posix()
        try:
            encoded = relative.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"input_not_regular: {relative}") from exc
        mode = node.lstat().st_mode
        if stat.S_ISDIR(mode):
            for child in node.iterdir():
                yield from walk(child)
        elif stat.S_ISREG(mode) and node != path:
            yield encoded, file_hash(node)
        else:
            raise ValueError(f"input_not_regular: {path if node == path else relative}")

    digest = hashlib.sha256(b"spotlab.dirmanifest.v1\n")
    for relative, sha256 in sorted(walk(path)):
        digest.update(relative + b"\0" + sha256.encode("ascii") + b"\n")
    return digest.hexdigest()


def input_locations(cfg: dict, *, include_overridden: bool = False) -> dict:
    """Map input field names to their declared path and kind for resume and merge."""
    locations = {}

    def add(field, table, key, kind="file"):
        if key in table:
            locations[field] = (input_path(table[key]), kind)

    add("provider", cfg, "provider")
    engine = cfg.get("engine") or {}
    add("engine.model", engine, "model")
    candidate = cfg.get("candidate") or {}
    roles = [role for role in ("aggregated", "prefill", "decode") if role in candidate]
    is_v3 = cfg.get("schema") == "run.v3"
    if is_v3:
        pricing = cfg.get("pricing") or {}
        for key in ("coverage", "meta", "rows"):
            add(f"pricing.{key}", pricing, key)
    for prefix, table in [("engine", engine)] + [
        (f"engine.{role}", engine.get(role) or {}) for role in ("prefill", "decode")
    ]:
        for key, kind in (("hardware_file", "file"), ("hardware", "file"),
                          ("spec", "file"), ("systems", "dir")):
            if key == "hardware" and (is_v3 or not table.get(key, "").endswith(".toml")):
                continue
            override_keys = ("hardware", "hardware_file") if key in ("hardware", "hardware_file") else (key,)
            if not include_overridden and prefix == "engine" and roles and all(
                any(k in (engine.get(role) or {}) for k in override_keys) for role in roles
            ):
                continue
            add(f"{prefix}.{key}", table, key, kind)

    add("workload.file", cfg.get("workload") or {}, "file", "file+sidecar")
    env = cfg.get("environment") or {}
    process = env.get("process") or {}
    add("environment.process.file", process, "file", "file+sidecar")
    add("environment.process.fit", process, "fit")
    add("environment.process.age_file", process, "age_file")
    for i, entry in enumerate(process.get("files") or []):
        add(f"environment.process.files.{i}.file", entry, "file", "file+sidecar")
    add("environment.unavailable.params", env.get("unavailable") or {}, "params")
    regional = env.get("regional_outage") or {}
    add("environment.regional_outage.params", regional, "params")
    if "calib" in regional and regional["calib"] != "none":
        add("environment.regional_outage.calib", regional, "calib")
    return locations


DEFAULT_CALIB_PROTOCOL = {
    "seeds_cal": [1001, 1200],
    "seeds_val": [2001, 2100],
    "measurement_window_d": [7.0, 67.0],
    "tol_cal": 0.001,
    "tol_val": 0.005,
    "fwer_alpha": 0.05,
}


def calib_key(r: dict, protocol: dict | None = None) -> str:
    """B2 calibration key (multizone.md §5, A.4, B.4): hashes R.environment with
    `regional_outage.calib`, `region_coupling`, and `region_coupling_reuse_az` stripped,
    alongside `pool_universe` and the calibration protocol. Mirrors Rust `config::calib_key`."""
    import copy

    env = copy.deepcopy(r["environment"])
    env.pop("region_coupling", None)
    env.pop("region_coupling_reuse_az", None)
    ro = env.get("regional_outage")
    if isinstance(ro, dict):
        ro.pop("calib", None)
    p = DEFAULT_CALIB_PROTOCOL if protocol is None else protocol
    proto = {
        "fwer_alpha": float(p["fwer_alpha"]),
        "measurement_window_d": [float(p["measurement_window_d"][0]), float(p["measurement_window_d"][1])],
        "seeds_cal": [int(p["seeds_cal"][0]), int(p["seeds_cal"][1])],
        "seeds_val": [int(p["seeds_val"][0]), int(p["seeds_val"][1])],
        "tol_cal": float(p["tol_cal"]),
        "tol_val": float(p["tol_val"]),
    }
    return id_of({"environment": env, "pool_universe": r["pool_universe"], "protocol": proto})


def candidate_identity(r: dict) -> dict:
    """Run.v3 candidate projection (mirrors Rust `identity::candidate_identity`)."""
    import copy

    pp = {
        role: {"pp": copy.deepcopy(table["pp"])}
        for role, table in (r.get("roles") or {}).items()
        if isinstance(table, dict) and "pp" in table
    }
    cand = copy.deepcopy(r["candidate"])
    return {"candidate": cand, "roles": pp} if pp else cand


def matched_fleet_key(
    r: dict,
    preset: str,
    k: int,
    launch: str = "same_zone",
    assign: str = "round_robin",
) -> str:
    """Stable matched-fleet pairing key (multizone.md §5): `id_of(candidate.v3)` with
    `placement` replaced by `{preset, k, launch, assign}` so rotated single-AZ reps pair."""
    cand = candidate_identity(r)
    replacement = {"assign": assign, "k": int(k), "launch": launch, "preset": preset}
    if "candidate" in cand and "roles" in cand:
        cand["candidate"]["placement"] = replacement
    else:
        cand["placement"] = replacement
    return id_of(cand)


def snapshot_inputs(cfg: dict, base, cache: dict, expected=None) -> dict:
    from pathlib import Path

    result = {}
    for field, (path, kind) in input_locations(cfg).items():
        path = Path(base) / path
        # Only canonicalize the primary file for kinds whose identity does not include
        # either a neighboring sidecar or the directory entry's symlink status.
        if kind == "file+sidecar":
            cache_path = path.parent.resolve() / path.name
        elif kind == "dir" and path.is_symlink():
            cache_path = path.parent.resolve() / path.name
        else:
            cache_path = path.resolve()
        cache_key = (cache_path, kind)
        try:
            if kind == "dir" and path.is_symlink():
                raise ValueError(f"input_not_regular: {path}")
            if cache_key not in cache:
                cache[cache_key] = content_id(path, kind)
        except (ValueError, OSError) as exc:
            if expected is None:
                raise
            raise ValueError(f"plan_stale: {field} {path} changed since planning; re-plan ({exc})") from exc
        entry = {"kind": kind, "sha256": cache[cache_key]}
        if expected is not None and expected.get(field) != entry:
            raise ValueError(f"plan_stale: {field} {path} changed since planning; re-plan")
        result[field] = entry
    if expected is not None and result.keys() != expected.keys():
        field = sorted(expected.keys() - result.keys())[0]
        raise ValueError(f"plan_stale: {field} is missing from the run config; re-plan")
    return result


def identity_batch(configs, bin_path, base):
    """Ask Rust for resolved v3 IDs, checking the hash of every printed R."""
    import subprocess
    from pathlib import Path

    import tomli_w

    base = Path(base).resolve()
    records = [json.dumps({"text": tomli_w.dumps(cfg), "base": str(base)}) for cfg in configs]
    if not records:
        return []
    proc = subprocess.run(
        [str(Path(bin_path).resolve()), "identity", "--batch"],
        input="\n".join(records) + "\n", text=True, capture_output=True, cwd=base, check=True,
    )
    results = [json.loads(line) for line in proc.stdout.splitlines()]
    if len(records) != len(results):
        raise ValueError("spotlab-run identity returned the wrong number of results")
    for result in results:
        if "error" in result:
            raise ValueError(result["error"])
        if id_of(result["r"]) != result["run_id"]:
            raise ValueError(f"identity parity mismatch for {result['run_id']}")
    return results
