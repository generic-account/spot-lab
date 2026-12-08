"""Static load grids and workload inputs for the frontier stage."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from .. import catalog as C
from .common import Options, PlanError, resolve

DEFAULT_MULTIPLIERS = [0.5, 1.0, 2.0]
DEFAULT_SEC_PER_SIM_HOUR = 15.0
U32_MAX = 2**32 - 1  # [workload].fixed_concurrency is a u32 in run.v2


def _positive(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _grid(section: dict, key: str, default: list, *, integers: bool = False) -> list:
    values = section.get(key, default)
    if not isinstance(values, list) or (key in section and not values and key != "hazards"):
        raise PlanError(f"[frontier].{key} must be a list of positive values")
    if any(not _positive(v) or (integers and type(v) is not int) for v in values):
        raise PlanError(f"[frontier].{key} needs positive {'integers' if integers else 'finite numbers'}")
    if integers and any(v > U32_MAX for v in values):
        raise PlanError(f"[frontier].{key} values must be <= {U32_MAX} (u32)")
    if len(set(values)) != len(values):
        raise PlanError(f"[frontier].{key} contains duplicates")
    return sorted(int(v) if integers else float(v) for v in values)


@dataclass(frozen=True)
class LoadPoint:
    axis: str
    value: int | float

    def meta(self) -> dict:
        return {"axis": self.axis, "value": self.value}


@dataclass
class Frontier:
    points: list[LoadPoint]
    hazards: list[float]
    sec_per_sim_hour: float

    @classmethod
    def read(cls, spec: dict) -> Frontier:
        section = spec.get("frontier")
        if not isinstance(section, dict):
            raise PlanError("plan --stage frontier requires a [frontier] table")
        unknown = set(section) - {"arrival_rate_multipliers", "session_arrival_rate_multipliers",
                                  "concurrency", "hazards", "sec_per_sim_hour"}
        if unknown:
            raise PlanError(f"unknown [frontier] keys: {sorted(unknown)}")
        workload = spec["workload"]
        form = workload.get("form", "request")
        op = (workload.get("composition") or {}).get("op", "replay")
        if form == "request" and op in ("replay", "splice"):
            axis = "arrival_rate_multiplier"
            if {"concurrency", "session_arrival_rate_multipliers"} & section.keys():
                raise PlanError("request-form [frontier] uses arrival_rate_multipliers")
        elif form == "session" and op in ("sessions", "replay"):
            axis = "session_arrival_rate_multiplier"
            if "arrival_rate_multipliers" in section:
                raise PlanError("session-form [frontier] uses session_arrival_rate_multipliers or concurrency")
        else:
            raise PlanError(f"[frontier] does not support workload form {form!r} with composition {op!r}")
        concurrency = _grid(section, "concurrency", [], integers=True)
        default = [] if concurrency else DEFAULT_MULTIPLIERS
        points = [LoadPoint(axis, v) for v in _grid(section, axis + "s", default)]
        points.extend(LoadPoint("concurrency", v) for v in concurrency)
        hazards = _grid(section, "hazards", [])
        env = spec.get("environment") or {}
        process = env.get("process") or {}
        if hazards and (process.get("name") != "regime_compound_k2" or not process.get("fit")):
            raise PlanError("[frontier].hazards needs [environment].process = { name = 'regime_compound_k2', fit = ... }")
        if hazards and ("h_by_pool" in env or "market_h_per_instance_day" in env):
            raise PlanError("[frontier].hazards cannot be combined with explicit pool or market hazards")
        windows = spec["windows"]
        end = windows.get("t_end_s")
        if not _positive(end) or end <= float(windows.get("t_warm_s", 0)):
            raise PlanError("[frontier] requires a numeric t_end_s greater than t_warm_s")
        rate = section.get("sec_per_sim_hour", DEFAULT_SEC_PER_SIM_HOUR)
        if not _positive(rate):
            raise PlanError("[frontier].sec_per_sim_hour must be positive and finite")
        return cls(points, hazards, float(rate))

    def effective_spec(self, spec: dict) -> dict:
        env = dict(spec.get("environment") or {})
        if self.hazards:
            env["h_per_instance_day"] = self.hazards
        else:
            # Preserve axes used in the failure-free environment and discard hazard-only axes.
            env = {k: v for k, v in env.items()
                   if k not in ("process", "h_per_instance_day", "h_by_pool", "shape", "regime_chain", "rho",
                                "market_h_per_instance_day", "shock_severity_shared", "per_type_hazard_ratio")}
        runs = dict(spec["runs"], modes=["failure_free", "long_horizon"] if self.hazards else ["failure_free"])
        robustness = {"headline_cells": (spec.get("robustness") or {}).get("headline_cells") or []}
        return dict(spec, environment=env, runs=runs, robustness=robustness)

    def expand(self, cells: list, workload: dict, opts: Options, warnings: list[str]) -> list:
        result = []
        src = resolve(opts, workload["file"])
        comp = workload.get("composition") or {"op": "replay"}
        op = comp.get("op", "replay")
        field = "rec_start_offset_s" if workload.get("form") == "session" else "arrival_s"
        for point in self.points:
            w = dict(workload, file=str(src), composition=dict(comp, op=op))
            if point.axis == "concurrency":
                w["fixed_concurrency"] = point.value
                w["composition"] = {"op": "sessions"}
            elif op == "sessions":
                rate = comp.get("rate")
                if rate == "calibrate":
                    rate = opts.calibrated_rate
                if not _positive(rate) or not _positive(rate * point.value):
                    raise PlanError("session frontier needs a positive numeric rate or a resolved 'calibrate' rate")
                w["composition"]["rate"] = float(rate * point.value)
            else:
                if point.value != 1.0:
                    w["file"] = str(_scaled_trace(src, opts.out, field, point.value))
                if op == "replay":
                    meta = json.loads(C._meta_path(Path(w["file"])).read_text())
                    if meta.get("duration_s", 0) < cells[0].t_end_s:
                        warnings.append(f"frontier {point.axis}={point.value:g}: replay ends before t_end_s; "
                                        "the arrival stream may be idle late in the window")
            for cell in cells:
                expanded = replace(cell, load=point.meta(), workload=w,
                                   axes={**cell.axes, f"frontier.{point.axis}": point.value})
                if cell.headline and cell.headline == cell.key:
                    expanded.headline = expanded.key  # a headline cell names itself, per load point
                result.append(expanded)
        return result


def _scaled_trace(src: Path, out: Path, field: str, multiplier: float) -> Path:
    """Cache scaled inputs by source bytes, sidecar bytes, field and multiplier."""
    meta_bytes = C._meta_path(src).read_bytes()
    with src.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256")
    digest.update(meta_bytes)
    digest.update(f"frontier-v1:{field}:{multiplier!r}".encode())
    dst = Path(out).resolve() / "workloads" / f"{src.name.split('.jsonl')[0]}-{digest.hexdigest()[:20]}.jsonl"
    meta_dst = C._meta_path(dst)
    if dst.exists() and meta_dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(meta_bytes)
    duration = meta.get("duration_s")
    if duration is not None:
        scaled = duration / multiplier
        if not math.isfinite(scaled):
            raise PlanError(f"{src}: scaled duration_s is not finite")
        meta["duration_s"] = scaled
    # Publish the trace after fully writing it. Concurrent planners produce identical files.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=dst.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            with C._open_text(src) as source:
                for line in source:
                    if line.strip():
                        row = json.loads(line)
                        time = row.get(field, 0.0) / multiplier
                        if not math.isfinite(time):
                            raise PlanError(f"{src}: scaled {field} is not finite")
                        row[field] = time
                        tmp.write(json.dumps(row, separators=(",", ":")) + "\n")
            tmp.close()
            temp_path.replace(dst)
        finally:
            temp_path.unlink(missing_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=dst.parent, delete=False) as tmp:
        json.dump(meta, tmp, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(meta_dst)
    return dst
