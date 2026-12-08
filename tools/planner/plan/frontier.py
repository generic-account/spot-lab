"""Static load grids and workload inputs for the frontier stage."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from tools.common.keyhash import keyed_uniform

from .. import catalog as C
from ..ids import id_of
from .cells import refund_horizon_s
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


# [environment] keys that only the fitted regime process reads (dropped from failure-free and
# trace-replay environments).
REGIME_ENV_KEYS = ("process", "h_per_instance_day", "h_by_pool", "shape", "regime_chain", "rho", "rho_region",
                   "market_h_per_instance_day", "shock_severity_shared", "per_type_hazard_ratio")


def _without_regime(env: dict) -> dict:
    """An [environment] with the fitted-process keys removed (and `unavailable` when it reads
    the fit), for failure-free and trace-replay environments."""
    out = {k: v for k, v in env.items() if k not in REGIME_ENV_KEYS}
    if isinstance(out.get("unavailable"), dict) and out["unavailable"].get("from_fit"):
        out.pop("unavailable")
    return out
TRACE_ARM_KEYS = {"name", "process", "offset_s"}
TRACE_PROCESS_KEYS = {"name", "file", "semantics", "binning", "pool_map"}


@dataclass(frozen=True)
class TraceArm:
    """A raw eviction-trace replay arm (`[frontier].trace_arms`, docs/design/frontier.md).

    Each run replays trace time [offset, ...) shifted to start at 0. With ``offset_s = "random"``
    the offset is keyed by (rep seed, arm name) and uniform over [0, duration_s - span_s], where
    span_s = t_end_s + the provider's refund horizon, so every replicate sees a different window
    that covers the measurement window and the refund tail, and all candidates and loads of one
    replicate see the same window (common random numbers)."""
    name: str
    process: dict  # run.v2 trace process without pool_map / t_offset_s
    source_pool: str  # "" until staged: the sidecar's single pool_map source
    duration_s: float
    offset_s: object  # "random" | float
    span_s: float = math.nan  # set when staged

    def identity(self) -> dict:
        """What a cell key must cover beyond the process table (which holds only the file)."""
        return {"name": self.name, "source_pool": self.source_pool, "offset_s": self.offset_s}

    @classmethod
    def read(cls, i: int, entry) -> TraceArm:
        where = f"[frontier].trace_arms[{i}]"
        if not isinstance(entry, dict) or set(entry) - TRACE_ARM_KEYS or not {"name", "process"} <= set(entry):
            raise PlanError(f"{where} needs keys name and process (optional offset_s)")
        name = entry["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise PlanError(f"{where}.name must be a plain identifier")
        proc = entry["process"]
        if not isinstance(proc, dict) or proc.get("name") != "trace" or not isinstance(proc.get("file"), str):
            raise PlanError(f"{where}.process must be {{ name = 'trace', file = ... }}")
        if set(proc) - TRACE_PROCESS_KEYS:
            raise PlanError(f"{where}.process: unsupported keys {sorted(set(proc) - TRACE_PROCESS_KEYS)} (the "
                            "planner sets t_offset_s and maps the trace pool to each candidate's spot pool)")
        pool_map = proc.get("pool_map") or {}
        if not isinstance(pool_map, dict) or len(pool_map) > 1:
            raise PlanError(f"{where}.process.pool_map: at most one trace pool (its value is ignored: "
                            "the planner maps it to each candidate's spot pool)")
        offset = entry.get("offset_s", "random")
        if offset != "random" and not (type(offset) in (int, float) and math.isfinite(offset) and offset >= 0):
            raise PlanError(f"{where}.offset_s must be 'random' or a finite number >= 0")
        return cls(name, {k: v for k, v in proc.items() if k != "pool_map"}, next(iter(pool_map), ""),
                   math.nan, offset if offset == "random" else float(offset))

    def stage(self, opts: Options, span_s: float) -> TraceArm:
        """Copy the trace and its sidecar into ``<plan>/traces/`` (the plan carries its inputs to
        workers, like ``workloads/``) and check the source pool and that the window fits."""
        src = resolve(opts, self.process["file"])
        if not src.name.endswith(".jsonl"):
            raise PlanError(f"trace arm {self.name}: {src.name}: only plain .jsonl pool-event files")
        meta_src = C._meta_path(src)
        if not src.exists() or not meta_src.exists():
            raise PlanError(f"trace arm {self.name}: {src} or its sidecar {meta_src.name} not found")
        meta_bytes = meta_src.read_bytes()
        meta = json.loads(meta_bytes)
        data = src.read_bytes()
        digest = hashlib.sha256(data + b"\0" + meta_bytes).hexdigest()[:20]
        dst = Path(opts.out).resolve() / "traces" / f"{src.name[:-len('.jsonl')]}-{digest}.jsonl"
        for path, payload in ((C._meta_path(dst), meta_bytes), (dst, data)):
            if not path.exists():  # content-addressed: publish whole files only
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                    tmp.write(payload)
                Path(tmp.name).replace(path)
        sources = sorted(meta.get("pool_map") or {})
        source = self.source_pool
        if not source and len(sources) != 1:
            raise PlanError(f"trace arm {self.name}: the sidecar maps {len(sources)} pools; "
                            "name the one to replay in process.pool_map")
        source = source or sources[0]
        if source not in sources:
            raise PlanError(f"trace arm {self.name}: pool {source!r} is not a pool_map source of the sidecar "
                            f"({sources})")
        duration = meta.get("duration_s")
        if not _positive(duration):
            raise PlanError(f"trace arm {self.name}: the sidecar needs a positive duration_s")
        if self.offset_s == "random" and duration <= span_s:
            raise PlanError(f"trace arm {self.name}: trace duration {duration:g} s <= run span {span_s:g} s "
                            "(t_end_s + refund horizon)")
        if self.offset_s != "random" and self.offset_s + span_s > duration:
            raise PlanError(f"trace arm {self.name}: offset_s {self.offset_s:g} + run span {span_s:g} s "
                            f"exceeds the trace duration {duration:g} s")
        return replace(self, process=dict(self.process, file=str(dst)), source_pool=source,
                       duration_s=float(duration), span_s=float(span_s))

    def offset(self, rep_seed: int) -> float:
        if self.offset_s != "random":
            return float(self.offset_s)
        return keyed_uniform(rep_seed, ["frontier_trace_offset", self.name]) * (self.duration_s - self.span_s)

    def run_process(self, spot_pools: list[str], rep_seed: int) -> dict:
        """The run.v2 process of one run: the trace pool mapped to the candidate's spot pool."""
        if len(spot_pools) != 1:
            raise PlanError(f"trace arm {self.name}: a candidate with {len(spot_pools)} spot pools "
                            "(one trace replays into exactly one simulated pool)")
        return dict(self.process, pool_map={self.source_pool: spot_pools[0]}, t_offset_s=self.offset(rep_seed))


@dataclass
class Frontier:
    points: list[LoadPoint]
    hazards: list[float]
    sec_per_sim_hour: float
    trace_arms: list[TraceArm]

    @classmethod
    def read(cls, spec: dict) -> Frontier:
        section = spec.get("frontier")
        if not isinstance(section, dict):
            raise PlanError("plan --stage frontier requires a [frontier] table")
        unknown = set(section) - {"arrival_rate_multipliers", "session_arrival_rate_multipliers",
                                  "concurrency", "hazards", "trace_arms", "sec_per_sim_hour"}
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
        raw_arms = section.get("trace_arms", [])
        if not isinstance(raw_arms, list):
            raise PlanError("[frontier].trace_arms must be a list of tables")
        arms = [TraceArm.read(i, a) for i, a in enumerate(raw_arms)]
        if len({a.name for a in arms}) != len(arms):
            raise PlanError("[frontier].trace_arms names must be unique")
        return cls(points, hazards, float(rate), arms)

    def effective_spec(self, spec: dict) -> dict:
        env = dict(spec.get("environment") or {})
        if self.hazards:
            env["h_per_instance_day"] = self.hazards
        else:
            # Preserve axes used in the failure-free environment and discard hazard-only axes.
            env = _without_regime(env)
        failure = bool(self.hazards or self.trace_arms)
        runs = dict(spec["runs"], modes=["failure_free", "long_horizon"] if failure else ["failure_free"])
        robustness = {"headline_cells": (spec.get("robustness") or {}).get("headline_cells") or []}
        return dict(spec, environment=env, runs=runs, robustness=robustness)

    def add_trace_cells(self, cells: list, opts: Options) -> list:
        """One replay cell per trace arm and distinct failure-free section: the base cell's
        lifecycle, network, provider and scalar environment with the trace process in place of
        the fitted one. Its failure-free runs equal the base cell's (same planner keys)."""
        if not self.trace_arms:
            return cells
        out, seen = list(cells), set()
        # A headline base cell first, so a deduplicated replay cell keeps its headline scope.
        for cell in sorted((c for c in cells if not c.alt), key=lambda c: not c.headline):
            env = copy.deepcopy(_without_regime(cell.environment))
            key = id_of({"environment": env, "lifecycle": cell.lifecycle, "network": cell.network,
                         "provider": cell.provider, "t_end_s": cell.t_end_s})
            if key in seen:
                continue
            seen.add(key)
            axes = {k: v for k, v in cell.axes.items()
                    if not (k.startswith("environment.") and k.split(".")[1] in REGIME_ENV_KEYS)}
            span = cell.t_end_s + refund_horizon_s(Path(cell.provider))
            for arm in self.trace_arms:
                staged = arm.stage(opts, span)
                out.append(replace(cell, environment=dict(env, process=dict(staged.process)), trace=staged,
                                   expected_losses=math.nan, regime_cycles=math.nan, burstiness_B=None,
                                   axes={**axes, "frontier.trace_arm": arm.name}))
        return out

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
                result.append(replace(cell, load=point.meta(), workload=w,
                                      axes={**cell.axes, f"frontier.{point.axis}": point.value}))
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
