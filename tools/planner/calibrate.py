"""`rate = "calibrate"` (schemas §5): λ_s = u · X_ref / E[offered tokens per session].

X_ref is the completed-token throughput of `reference_candidate` in a failure-free saturation
run (arrivals ≈ 2× capacity) on rep 0. Capacity is unknown up front, so the stage iterates:

    run at λ → X = completed_tokens / (t_end − t_warm), E = offered_tokens / n_counted
    saturated iff offered rate λ·E ≥ 1.9 X  → X_ref = X, done
    else λ ← max(2 X / E, 4 λ)                (below capacity: grow fast)

The saturation runs use the session composition itself (closed-loop releases at rate λ);
spotlab-run has no open-loop mode for the session form (reported as a spec ambiguity).
Result: `<plan out>/calibration.json`, read by `plan()`.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional

import tomli_w

from . import plan as P
from .ids import content_id
from .plan.common import router_overrides


def binary_run_fn(bin_path: Path, work: Path, cwd: Optional[Path] = None) -> Callable[[dict, int], dict]:
    def run(cfg: dict, it: int) -> dict:
        d = Path(work) / f"iter{it}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        (d / "in.toml").write_text(tomli_w.dumps(cfg))
        r = subprocess.run([str(bin_path), str(d / "in.toml"), str(d)], capture_output=True, text=True,
                           cwd=str(cwd or Path.cwd()))
        if r.returncode != 0:
            raise RuntimeError(f"calibration run {it} failed: {r.stderr[-2000:]}")
        return json.loads((d / "summary.json").read_text())

    return run


# [engine] path keys hashed by file content (tools/planner/ids.content_id). `hardware` only when
# a TOML. `systems` enters by its directory name instead: that name is already the AISim data pin
# (e.g. local-1532e7b8a25266a9-7874681bc00f), and burst workers stage only a subset of the
# directory, so its content would differ between a local and a staged copy of the same pin.
_ENGINE_FILES = ("model", "spec", "hardware", "hardware_file")


def _portable(k: str, v, root: Optional[Path]):
    """A path value as its content ID when it is a regular file here, else its file name
    (synthetic paths, the systems pin); any other value unchanged. Relative paths resolve against
    ``root`` (the planner root, as `plan.resolve` does)."""
    if not isinstance(v, str) or k not in _ENGINE_FILES + ("systems",) or (k == "hardware" and not v.endswith(".toml")):
        return v
    p = Path(v)
    if k == "systems":
        return p.name
    if not p.is_absolute() and root is not None:
        p = Path(root) / p
    try:
        return content_id(p, "file")
    except (OSError, ValueError):
        return p.name


def serving_digest(cfg: dict, root: Optional[Path] = None) -> str:
    """Digest of a run config's serving side: [engine] (KV capacity, scheduler, routers),
    [candidate], [roles] and [placement]. A calibration is valid only for the reference
    candidate's serving config it was measured on. Host-portable: the [engine] model, AISim
    spec and hardware TOML enter by content and the systems root by its pin name, so a
    calibration made in one checkout or on a burst worker is reused in another, and an edited
    model TOML or another systems pin invalidates it."""

    def portable(eng):
        if not isinstance(eng, dict):
            return eng
        return {k: portable(_portable(k, v, root)) for k, v in eng.items()}

    part = {k: cfg.get(k) for k in ("engine", "candidate", "roles", "placement")}
    part["engine"] = portable(part["engine"])
    return hashlib.sha256(json.dumps(part, sort_keys=True, default=str).encode()).hexdigest()[:16]


def reference_run_config(spec: dict, opts: P.Options, cands, lam: float) -> dict:
    """The reference candidate's failure-free rep-0 config at session rate ``lam``."""
    comp = spec["workload"].get("composition") or {}
    ref = comp.get("reference_candidate")
    match = [c for c in cands if c.feasible and c.key == ref]
    if not match:
        raise P.PlanError(f"reference_candidate {ref!r} is not a feasible candidate_key (see candidates.parquet)")
    cand = match[0]
    cell = P.expand_cells(dict(spec, environment=spec.get("environment", {})), opts)[0]
    w = spec["windows"]
    t_warm = float(w.get("t_warm_s", 0.0))
    t_end = float(w["t_end_s"]) if w.get("t_end_s") != "auto" else t_warm + opts.first_order_window_s
    o = P.Options(**{**opts.__dict__, "calibrated_rate": lam})
    return P.run_config(spec, cand, cell, "failure_free", 0, sorted(cand.pools(opts.zone)), o, t_end)


def calibrate(spec_path: Path, opts: P.Options, run_fn: Callable[[dict, int], dict], *,
              initial_rate: float = 0.01, max_iter: int = 10) -> dict:
    spec = P.load_spec(spec_path, opts.root)
    comp = spec["workload"].get("composition") or {}
    if comp.get("op") != "sessions" or comp.get("rate") != "calibrate":
        raise P.PlanError("calibrate: workload composition is not sessions with rate = 'calibrate'")
    u = float(comp.get("utilization", 0.7))
    ref = comp.get("reference_candidate")
    ctx = P.build_context(spec, opts)
    cands = [c for c in P.enumerate_candidates(spec, ctx) if c.feasible]
    lam = float(initial_rate)
    iters = []
    for it in range(max_iter):
        cfg = reference_run_config(spec, opts, cands, lam)
        s = run_fn(cfg, it)
        T = s["window"][1] - s["window"][0]
        X = s["completed_tokens"] / T
        E = s["offered_tokens"] / s["n_counted"] if s["n_counted"] else float("nan")
        offered_rate = lam * E
        sat = offered_rate >= 1.9 * X
        iters.append({"lambda": lam, "X_tok_s": X, "E_tok_per_session": E, "offered_tok_s": offered_rate, "saturated": sat})
        if sat and offered_rate > 2.5 * X and not any(i.get("refine") for i in iters):
            iters[-1]["refine"] = True  # far past saturation: rerun at exactly 2× capacity
            lam = 2.0 * X / E
            continue
        if sat:
            out = {"schema": "spotlab.calibration.v1", "reference_candidate": ref, "utilization": u, "X_ref_tok_s": X,
                   "E_tok_per_session": E, "lambda_s": u * X / E, "iterations": iters,
                   "serving_digest": serving_digest(cfg, opts.root)}
            routers = router_overrides(spec)
            if routers:
                out["router_overrides"] = routers
            Path(opts.out).mkdir(parents=True, exist_ok=True)
            (Path(opts.out) / "calibration.json").write_text(json.dumps(out, indent=1) + "\n")
            return out
        lam = max(2.0 * X / E, 4.0 * lam)
    raise RuntimeError(f"calibration did not saturate in {max_iter} iterations: {iters}")
