"""Runner: executes a plan's run.v2 configs with `spotlab-run` (arch §10.2 S0, schemas §6).

* Process pool (default 3 workers) with memory admission: a run starts only if the sum of the
  estimated peak RSS of running runs plus its own stays under ``mem_cap_mb`` (default 1500).
  Estimates come from `timing.json` `peak_rss_kib` of finished runs (same candidate, else the
  max seen, else ``default_rss_mb``), and live RSS from /proc is used when larger.
* Resumable: `runs/<exp>/index.jsonl` is append-only; runs whose latest entry is `ok` or
  `infeasible(...)` are skipped (`error` too unless ``retry_errors``).
* Layout: a run executes in `runs/<exp>/.work/<planner_key>/`, then moves to
  `runs/<exp>/<run_id>/` (run_id read back from manifest.json). Failures go to
  `runs/<exp>/failed/<planner_key>/` with `status.json` and `stderr.log`.
* Budget (arch §10.2): Σ horizon_h × sec_per_sim_hour ≤ cpu_hours·3600, with
  sec_per_sim_hour measured from finished runs as wall_s per hour of horizon (t_end_s; the
  simulated tail past t_end is thus folded into the rate). Failure-free runs go first (they are the pilot
  measurement); before the first failure run, if over budget and no failure result exists,
  the experiment's `reduction_rules` are applied in order (re-planning) until it fits.
* Status: `ok`; `infeasible(<reason>)` only for failure-free runs (static packing/OOM errors
  reported by spotlab-run, or instability when the summary exposes a backlog); `error`
  otherwise. Failure runs of a candidate whose failure-free run was infeasible are skipped
  as infeasible (seed-independent, arch §10.1).
"""
from __future__ import annotations

import heapq
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import tomli_w

from tools.common.run_files import read_run_index
from tools.paths import data_root as default_data_root, repo_root

from . import outputs as OUT
from .ids import id_of, input_locations, input_path, snapshot_inputs

DEFAULT_BIN = "bin/spotlab-run"  # relative to a checkout (tools/cargo_shared.sh copies builds there)

INFEASIBLE_PATTERNS = [
    (re.compile(r"do not pack|must divide", re.I), "packing"),
    (re.compile(r"out of memory|\boom\b|does not fit|kv capacity|exceeds (the )?kv", re.I), "oom"),
]


class BudgetExceeded(Exception):
    pass


class RunMergeError(ValueError):
    pass


class BinaryMismatch(RuntimeError):
    """The spotlab-run binary is not the one the plan's sizing.json was measured with."""


@dataclass
class RunnerOptions:
    plan_dir: Path
    runs_dir: Path
    bin: Path = Path(DEFAULT_BIN)
    workers: int = 3
    mem_cap_mb: float = 1500.0
    default_rss_mb: float = 600.0
    default_sec_per_sim_hour: Optional[float] = None
    retry_errors: bool = False
    ignore_budget: bool = False
    timeout_s: Optional[float] = None
    cwd: Optional[Path] = None
    poll_s: float = 0.2
    log: Callable[[str], None] = field(default=lambda s: print(s, file=sys.stderr, flush=True))
    root: Optional[Path] = None
    data_root: Optional[Path] = None
    shard: Optional[tuple[int, int]] = None
    only: Optional[str] = None  # "failure_free" | "failure": run one phase only (sharded budget gate)
    # Run only these replicate indices (meta.rep), selected before sharding: a later top-up of
    # extra seeds from the same plan. Like a shard, a subset never applies budget reduction.
    reps: Optional[frozenset] = None
    # spotlab-run --outputs level (outputs v1, design §6). None: the flag is not passed, so pinned old
    # binaries keep working; never part of run ids or spec_hash. Raising a finished run's level is
    # `backfill-outputs`, not a rerun (is_done ignores the level).
    outputs: Optional[str] = None
    # spotlab-run --passes (per-pass tables, schemas §6.7.9): on when set here or when the plan's spec
    # has `[outputs] passes = true` (plan.json "passes"). Never part of run ids or spec_hash.
    passes: bool = False


# ------------------------------------------------------------------------------ plan / index
def load_plan(plan_dir: Path) -> List[dict]:
    return [json.loads(l) for l in (Path(plan_dir) / "plan.jsonl").read_text().splitlines() if l.strip()]


def _read_index(runs_dir: Path, log: Optional[Callable[[str], None]] = None) -> tuple[Dict[str, dict], Optional[int]]:
    return read_run_index(Path(runs_dir), recover_tail=True, log=log)


def read_index(runs_dir: Path, *, log: Optional[Callable[[str], None]] = None) -> Dict[str, dict]:
    return _read_index(runs_dir, log=log)[0]


def append_index(runs_dir: Path, entry: dict) -> None:
    with open(Path(runs_dir) / "index.jsonl", "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def parse_shard(value: str) -> tuple[int, int]:
    try:
        i, n = map(int, value.split("/"))
        if 0 <= i < n:
            return i, n
    except ValueError:
        pass
    raise ValueError(f"shard must be I/N with 0 <= I < N, not {value!r}")


def parse_reps(value: str) -> frozenset:
    """``--reps 1,2``: non-negative replicate indices."""
    try:
        reps = frozenset(int(x) for x in value.split(","))
        if reps and min(reps) >= 0:
            return reps
    except ValueError:
        pass
    raise ValueError(f"reps must be comma-separated replicate indices >= 0, not {value!r}")


def select_reps(lines: List[dict], reps: frozenset) -> List[dict]:
    """The plan lines whose replicate index (``meta.rep``) is in ``reps``."""
    return [l for l in lines if (l.get("meta") or {}).get("rep", 0) in reps]


def _line_cost(line: dict) -> Optional[float]:
    """Relative cost of a plan line: its ``estimated_wall_s`` when the planner wrote one, else its
    horizon (the budget model is linear in horizon at one sec_per_sim_hour, so the rate cancels)."""
    for k in ("estimated_wall_s", "horizon_s"):
        v = line.get(k)
        if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
            return float(v)
    return None


def shard_lines(lines: List[dict], shard: tuple[int, int]) -> List[dict]:
    """The lines of shard ``I/N``: a pure function of plan.jsonl (never of the runs index, the
    run order or the host), so a re-run or a preempted task's rerun gets the same set.

    Runnable (``planned``) lines are sorted by planner_key and assigned greedily, largest cost
    first, to the least-loaded shard (LPT; ties by shard index, so equal costs degrade to
    round-robin over the sorted keys). Without any cost, plain round-robin over the sorted keys.
    Unsupported lines go to no shard. Failure runs may land on another shard than their
    failure-free run; `merge_runs` applies the failure-free-infeasible skip across shards."""
    i, n = shard
    planned = sorted((l for l in lines if l["status"] == "planned"), key=lambda l: l["planner_key"])
    costs = {l["planner_key"]: _line_cost(l) for l in planned}
    known = [c for c in costs.values() if c is not None]
    if known:
        typical = statistics.median(known)
        loads = [(0.0, j) for j in range(n)]
        keys = set()
        for cost, key in sorted(((costs[l["planner_key"]] or typical, l["planner_key"]) for l in planned),
                                key=lambda p: (-p[0], p[1])):
            load, j = heapq.heappop(loads)
            if j == i:
                keys.add(key)
            heapq.heappush(loads, (load + cost, j))
    else:
        keys = {l["planner_key"] for l in planned[i::n]}
    return [l for l in lines if l["planner_key"] in keys]


def _local_root(given: Optional[Path], recorded: Optional[str], fallback, probe: str) -> Path:
    """The local root for a recorded plan root: the explicit one, else the recorded root when it
    still exists here (same host: no relocation), else ``fallback``."""
    if given is not None:
        return Path(given).resolve()
    if recorded and (Path(recorded) / probe).exists():
        return Path(recorded).resolve()
    return Path(fallback() if callable(fallback) else fallback).resolve()


def relocate_paths(value, prefixes: list[tuple[Path, Path]]):
    """Rewrite absolute path prefixes in parsed TOML values (``prefixes`` longest first)."""
    if isinstance(value, dict):
        return {k: relocate_paths(v, prefixes) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate_paths(v, prefixes) for v in value]
    if isinstance(value, str) and value.startswith("/"):
        p = Path(value)
        for old, new in prefixes:
            if p.is_relative_to(old):
                return value if old == new else str(new / p.relative_to(old))
    return value


def path_prefixes(options: dict, root: Path, data_root: Path, plan_dir: Optional[Path] = None) -> list:
    """(recorded prefix, local prefix) pairs, longest recorded prefix first: the plan's own output
    dir, the physical data/ dir (run configs hold resolved paths, so data/ may be a symlink
    target outside either root), <data_root>/data, the repo root and the data root."""
    pairs = []
    if plan_dir is not None and options.get("out"):
        pairs.append((Path(options["out"]), plan_dir))
    if options.get("data_dir"):
        pairs.append((Path(options["data_dir"]), (data_root / "data").resolve()))
    if options.get("data_root"):
        pairs.append((Path(options["data_root"]) / "data", (data_root / "data").resolve()))
    if options.get("root"):
        pairs.append((Path(options["root"]), root))
    if options.get("data_root"):
        pairs.append((Path(options["data_root"]), data_root))
    return sorted(pairs, key=lambda pair: -len(pair[0].parts))


def _stale_field(line: dict, entry: dict) -> Optional[str]:
    expected = line.get("inputs")
    if expected is not None:
        recorded = entry.get("inputs")
        if recorded is None and not expected and line.get("schema") != "run.v3":
            recorded = {}
        if not isinstance(recorded, dict):
            return "inputs"
        for field in sorted(expected.keys() | recorded.keys()):
            if expected.get(field) != recorded.get(field):
                return field
    if (line.get("schema") == "run.v3" and entry.get("status") == "ok"
            and entry.get("run_id") != line["planner_key"]):
        return "run_id"
    return None


def is_done(e: Optional[dict], retry_errors: bool, *, line: Optional[dict] = None) -> bool:
    if not e or (line is not None and _stale_field(line, e)):
        return False
    st = e.get("status", "")
    return st in ("ok", "skipped") or st.startswith("infeasible") or (st == "error" and not retry_errors)


# ------------------------------------------------------------------------------ measurements
def _timing(runs_dir: Path, e: dict) -> Optional[dict]:
    if not e.get("dir"):
        return None
    p = Path(runs_dir) / e["dir"] / "timing.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _horizon_s(runs_dir: Path, e: dict) -> Optional[float]:
    """The run's horizon t_end_s (summary window end). Budget rates are per hour of *horizon*
    (the planned quantity), so the post-t_end tail (refund horizon, drain) is inside the rate."""
    try:
        return float(json.loads((Path(runs_dir) / e["dir"] / "summary.json").read_text())["window"][1])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def measured(runs_dir: Path, index: Dict[str, dict]) -> Dict[str, dict]:
    """Per candidate_key: lists of sec_per_sim_hour and peak RSS (MB) from finished runs."""
    out: Dict[str, dict] = {}
    for e in index.values():
        if e.get("status") != "ok":
            continue
        t = _timing(runs_dir, e)
        if not t:
            continue
        c = (e.get("meta") or {}).get("candidate_key", "")
        d = out.setdefault(c, {"spsh": [], "rss_mb": []})
        horizon = _horizon_s(runs_dir, e) or t.get("sim_s")
        if horizon and t.get("wall_s") is not None:
            d["spsh"].append(t["wall_s"] / (horizon / 3600.0))
        if t.get("peak_rss_kib"):
            d["rss_mb"].append(t["peak_rss_kib"] / 1024.0)
    return out


def est_spsh(m: Dict[str, dict], cand: str, default: Optional[float]) -> Optional[float]:
    if m.get(cand, {}).get("spsh"):
        return statistics.median(m[cand]["spsh"])
    allv = [x for d in m.values() for x in d["spsh"]]
    if allv:
        return max(allv)  # conservative for an unmeasured candidate
    return default


def est_rss(m: Dict[str, dict], cand: str, default: float) -> float:
    if m.get(cand, {}).get("rss_mb"):
        return 1.1 * max(m[cand]["rss_mb"])
    allv = [x for d in m.values() for x in d["rss_mb"]]
    return 1.1 * max(allv) if allv else default


def ff_infeasible(index: Dict[str, dict]) -> set:
    """(candidate_key, failure-free cell) pairs whose failure-free run was infeasible."""
    out = set()
    for e in index.values():
        m = e.get("meta") or {}
        if m.get("mode") == "failure_free" and str(e.get("status", "")).startswith("infeasible"):
            # A re-billed failure-free run stands for its siblings too (search-v3 §3.10).
            for c in [m.get("candidate_key")] + [s.get("candidate_key") for s in m.get("ff_siblings") or []]:
                out.add((c, m.get("cell")))
    return out


ENV_ID_SECTIONS = ("environment", "lifecycle", "network", "provider")  # Rust manifest.rs env_id


def _restore_identity(work: Path, manifest: dict, original_text: str,
                      planner_key: Optional[str] = None) -> Optional[str]:
    """Give a run executed from ``relocated.toml`` the identity of the planned TOML.

    spotlab-run hashes the whole parsed TOML (``run_id``) and its environment sections
    (``env_id``), paths included, so the relocated file gets different ids. `ids.id_of`
    mirrors Rust's (canonical JSON + key_hash). It is checked on the file Rust actually hashed (it must
    reproduce both ids Rust wrote), then applied to the planned file. ``run.toml`` is
    replaced by the planned text, and the run dir also keeps ``relocated.toml``. Host paths the
    binary echoed into the manifest (e.g. ``components``) are mapped back to the planned ones
    (`outputs.relocation_map`, exact strings), so the manifest does not depend on where the run executed.
    ``manifest`` is updated in place. Returns an error message (the run is then recorded as
    failed) when Python and Rust disagree."""
    executed = tomllib.loads((work / "relocated.toml").read_text())
    original = tomllib.loads(original_text)
    env = lambda cfg: {k: cfg.get(k, {}) for k in ENV_ID_SECTIONS}  # noqa: E731
    v3 = original.get("schema") == "run.v3"
    if v3 and manifest.get("run_id") != planner_key:
        return f"relocation_changed_id: {manifest.get('run_id')} != {planner_key}"
    if not v3 and (manifest.get("run_id") != id_of(executed) or manifest.get("env_id") != id_of(env(executed))):
        return (f"relocation: id_of {id_of(executed)}/{id_of(env(executed))} != spotlab-run "
                f"run_id/env_id {manifest.get('run_id')}/{manifest.get('env_id')} for relocated.toml; "
                "cannot restore the planned run identity")
    try:
        restored = OUT.unrelocate(manifest, OUT.relocation_map(original, executed))
    except ValueError as e:
        return str(e)
    manifest.clear()
    manifest.update(restored)
    if not v3:
        manifest.update(run_id=id_of(original), env_id=id_of(env(original)),
                        relocated={"run_id": id_of(executed), "env_id": id_of(env(executed))})
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (work / "run.toml").write_text(original_text)
    return None


def _skipped_entry(key: str, meta: dict, status: str, inputs=None) -> dict:
    return {"planner_key": key, "meta": meta, "run_id": None, "dir": None,
            "status": status, "reason": "failure-free run infeasible", "inputs": inputs}


# Index fields and run-dir files that differ between two executions of the same deterministic run
# (host paths, wall clock, the worker-specific relocated config); ignored when comparing duplicates.
VOLATILE_ENTRY_KEYS = ("wall_s", "plan_dir", "reason", "exit_code", "outputs_level", "outputs_warning")
VOLATILE_FILES = ("timing.json", "stderr.log", "relocated.toml", "status.json")


def _comparable_entry(entry: dict) -> dict:
    out = {k: v for k, v in entry.items() if k not in VOLATILE_ENTRY_KEYS}
    if entry.get("status") != "error":
        out["reason"] = entry.get("reason")  # skip reasons are deterministic; error tails are not
    return out


def _same_run_dir(a: Path, b: Path) -> bool:
    """Same run up to volatile files, by the outputs-v1 core-set rule (`outputs.compare_run_dirs`)."""
    return not OUT.compare_run_dirs(a, b, VOLATILE_FILES)


def _fmt_keys(keys: List[str], limit: int = 5) -> str:
    head = ", ".join(keys[:limit])
    return f"{head}, ... (+{len(keys) - limit} more)" if len(keys) > limit else head


def merge_runs(out: Path, sources: List[Path], plan_dir: Optional[Path] = None,
               allow_partial: bool = False,
               log: Optional[Callable[[str], None]] = None) -> dict:
    """Merge the runs dirs of plan shards (``run --shard``) into a new runs dir ``out`` that the
    analysis reads as if one runner had produced it.

    Per planner key, the latest index entry of each source is taken with the artifacts it points
    to. A key present in several sources must agree, up to `VOLATILE_ENTRY_KEYS` and
    `VOLATILE_FILES` (a rerun of a preempted task repeats deterministic runs), with run dirs
    compared by the outputs-v1 core set (`outputs.compare_run_dirs`; design §6): when they
    agree, the run dir with the higher output level (`legacy` < minimal < standard < full)
    wins. A finished entry (ok / infeasible) supersedes an ``error`` one; anything else is a
    conflict and nothing is written. Run dirs are hard-linked into ``out`` (copied across
    filesystems), and each entry with a run gets ``outputs_level`` read back from its dir. As in a single runner, failure runs of a candidate whose failure-free run was
    infeasible (possibly on another shard) become skipped entries without artifacts. When the
    plan is known (``plan_dir``, else the existing ``plan_dir`` recorded in merged entries, else
    ``<out>/../plan`` when it holds plan.jsonl), the merged keys must equal the plan's planned
    keys: extra keys always fail; missing keys fail unless ``allow_partial`` downgrades them to
    a warning. Each entry's ``plan_dir`` is set to that plan dir (or dropped if unknown)."""
    out = Path(out).absolute()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise RunMergeError(f"{out}: merge output must be empty or absent")
    warn = log or (lambda s: print(s, file=sys.stderr, flush=True))
    entries: Dict[str, tuple] = {}
    owners: Dict[Path, str] = {}
    superseded = 0
    upgraded = 0
    source_entries: list[tuple[str, dict]] = []
    conflicts: list[str] = []
    for src in sources:
        src = Path(src).resolve()
        if not (src / "index.jsonl").is_file():
            raise RunMergeError(f"{src}: missing index.jsonl")
        try:
            src_index = read_index(src, log=warn)
        except ValueError as e:
            raise RunMergeError(str(e)) from None
        for key, entry in src_index.items():
            source_entries.append((key, entry))
            artifacts = None
            if entry.get("dir"):
                rel = Path(entry["dir"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise RunMergeError(f"{src}: invalid run directory {entry['dir']!r}")
                artifacts = src / rel
                if not artifacts.is_dir():
                    raise RunMergeError(f"{src}: missing run directory {entry['dir']!r} of {key}")
                if owners.setdefault(rel, key) != key:
                    raise RunMergeError(f"run directory {entry['dir']!r} is shared by planner keys {owners[rel]} and {key}")
            if key not in entries:
                entries[key] = (entry, artifacts, src)
                continue
            prev, prev_artifacts, prev_src = entries[key]
            prev_done, done = is_done(prev, False) and prev["status"] != "error", is_done(entry, False) and entry["status"] != "error"
            if prev_done and not done:
                superseded += 1
                continue
            if done and not prev_done:
                superseded += 1
                entries[key] = (entry, artifacts, src)
                continue
            diffs = [] if _comparable_entry(prev) == _comparable_entry(entry) else ["index entries differ"]
            if (prev_artifacts is None) != (artifacts is None):
                diffs.append("run directory present in one source only")
            elif artifacts is not None:
                diffs += OUT.compare_run_dirs(prev_artifacts, artifacts, VOLATILE_FILES)
            if diffs:
                conflicts.append(f"conflicting results for planner key {key} in {prev_src} and {src}: "
                                 + "; ".join(diffs[:5]))
            if (artifacts is not None
                    and OUT.LEVEL_RANK[OUT.run_level(artifacts)] > OUT.LEVEL_RANK[OUT.run_level(prev_artifacts)]):
                upgraded += 1
                entries[key] = (entry, artifacts, src)

    if plan_dir is None:
        recorded = sorted({Path(e["plan_dir"]).resolve() for e, _, _ in entries.values()
                           if e.get("plan_dir") and (Path(e["plan_dir"]) / "plan.jsonl").is_file()})
        if len(recorded) > 1:
            raise RunMergeError(f"merged entries reference multiple plan dirs ({', '.join(map(str, recorded))}); pass --plan")
        if len(recorded) == 1:
            plan_dir = recorded[0]
        else:
            default = out.parent / "plan"
            plan_dir = default.resolve() if (default / "plan.jsonl").is_file() else None
    elif not (Path(plan_dir) / "plan.jsonl").is_file():
        raise RunMergeError(f"{plan_dir}: not a plan dir (no plan.jsonl)")
    else:
        plan_dir = Path(plan_dir).resolve()

    warnings: List[str] = []
    if plan_dir is not None:
        plan_lines = {l["planner_key"]: l for l in load_plan(plan_dir) if l.get("status") == "planned"}
        planned = set(plan_lines)
        merged_keys = set(entries)
        extra = sorted(merged_keys - planned)
        missing = sorted(planned - merged_keys)
        if extra and missing and not allow_partial:
            raise RunMergeError(
                f"merged keys do not match plan {plan_dir}: "
                f"{len(missing)} missing ({_fmt_keys(missing)}); "
                f"{len(extra)} extra ({_fmt_keys(extra)})"
            )
        if extra:
            raise RunMergeError(f"{len(extra)} extra run key(s) not in plan {plan_dir}: {_fmt_keys(extra)}")
        if missing:
            if not allow_partial:
                raise RunMergeError(
                    f"{len(missing)} missing planned run key(s) from plan {plan_dir}: {_fmt_keys(missing)} "
                    "(pass --allow-partial to merge a partial set)"
                )
            msg = (f"warning: partial merge against {plan_dir}: "
                   f"{len(missing)}/{len(planned)} planned run key(s) missing ({_fmt_keys(missing)})")
            warn(msg)
            warnings.append(msg)

        legacy_contents = {}
        configs = {}
        for key, entry in source_entries:
            line = plan_lines[key]
            if key not in configs:
                path = plan_dir / line["toml"] if line.get("toml") else None
                configs[key] = tomllib.loads(path.read_text()) if path is not None and path.is_file() else {}
            cfg = configs[key]
            line["schema"] = cfg.get("schema", line.get("schema"))
            if field := _stale_field(line, entry):
                raise RunMergeError(f"stale_entry {key} {field}")
            if line.get("inputs") is None:
                locations = input_locations(cfg)
                snapshot = entry.get("inputs") or {}
                for field in sorted(locations.keys() - snapshot.keys()):
                    raise RunMergeError(f"stale_entry {key} {field}")
                for field, content in snapshot.items():
                    if field in locations:
                        path, _ = locations[field]
                        group = (field, Path(path))
                        if content != legacy_contents.setdefault(group, content):
                            raise RunMergeError(f"stale_entry: inconsistent {field} across shards")
    if conflicts:
        raise RunMergeError(conflicts[0])

    # Seed-independent failure-free infeasibility (arch §10.1), across shards.
    infeasible: Dict[tuple, str] = {}
    for key in sorted(entries):
        for group in ff_infeasible({key: entries[key][0]}):
            infeasible.setdefault(group, entries[key][0]["status"])

    counts: Dict[str, int] = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp) / "runs"
        stage.mkdir()
        with (stage / "index.jsonl").open("w") as index:
            for key in sorted(entries):
                entry, artifacts, _ = entries[key]
                meta = entry.get("meta") or {}
                status = infeasible.get((meta.get("candidate_key"), meta.get("ff_cell")))
                if status and meta.get("mode") != "failure_free" and entry.get("reason") != "failure-free run infeasible":
                    entry, artifacts = _skipped_entry(key, meta, status, entry.get("inputs")), None
                entry = {k: v for k, v in entry.items() if k != "plan_dir"}
                if plan_dir is not None:
                    entry["plan_dir"] = str(plan_dir)
                if artifacts is not None:
                    OUT.link_tree(artifacts, stage / entry["dir"])
                    if entry.get("run_id"):
                        entry["outputs_level"] = OUT.run_level(artifacts)
                index.write(json.dumps(entry, sort_keys=True) + "\n")
                st = str(entry.get("status", "")).split("(")[0]
                counts[st] = counts.get(st, 0) + 1
        if out.exists():
            out.rmdir()
        stage.rename(out)
    return {"n_runs": len(entries), "counts": counts, "superseded_errors": superseded, "level_upgrades": upgraded,
            "plan_dir": str(plan_dir) if plan_dir is not None else None, "warnings": warnings}


def budget_report(lines: List[dict], index: Dict[str, dict], runs_dir: Path, cpu_hours: Optional[float],
                  default_spsh: Optional[float]) -> dict:
    """Spent = wall time of every finished run (incl. candidates later removed by reduction);
    remaining = Σ horizon_h × estimated sec per horizon hour over planned, unfinished runs."""
    m = measured(runs_dir, index)
    done_s = sum(((_timing(runs_dir, e) or {}).get("wall_s") or 0.0) for e in index.values() if e.get("status") == "ok")
    remaining_s = 0.0
    unknown = 0
    bad = ff_infeasible(index)
    for l in lines:
        if l["status"] != "planned" or is_done(index.get(l["planner_key"]), retry_errors=False):
            continue
        if (l["meta"]["candidate_key"], l["meta"].get("ff_cell")) in bad:
            continue  # will be skipped as infeasible
        s = est_spsh(m, l["meta"]["candidate_key"], default_spsh)
        if s is None:
            unknown += 1
            continue
        remaining_s += l["horizon_s"] / 3600.0 * s
    budget_s = cpu_hours * 3600.0 if cpu_hours else math.inf
    return {"done_s": done_s, "remaining_est_s": remaining_s, "unmeasured_runs": unknown, "budget_s": budget_s,
            "fits": (done_s + remaining_s) <= budget_s}


# ------------------------------------------------------------------------------ execution
def classify_failure(stderr: str, mode: str) -> str:
    if mode == "failure_free":
        for pat, why in INFEASIBLE_PATTERNS:
            if pat.search(stderr):
                return f"infeasible({why})"
    return "error"


def runtime_infeasible(summary: dict) -> Optional[str]:
    """arch §10.1 'unstable': queued work at t_end > 10% of window arrivals and still growing
    over the last quarter. summary.v1 has no backlog field yet; when Rust adds
    `backlog = {queued_at_t_end, window_arrivals, growing_last_quarter}` this applies it."""
    b = summary.get("backlog")
    if not b:
        return None
    if b.get("window_arrivals") and b["queued_at_t_end"] > 0.1 * b["window_arrivals"] and b.get("growing_last_quarter"):
        return "infeasible(unstable)"
    return None


def _live_rss_mb(pid: int) -> float:
    try:
        for l in Path(f"/proc/{pid}/status").read_text().splitlines():
            if l.startswith("VmRSS:"):
                return int(l.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


@dataclass
class _Running:
    line: dict
    proc: subprocess.Popen
    work: Path
    est_mb: float
    t0: float
    err_f: object
    original_config: Optional[str]


class Runner:
    def __init__(self, opts: RunnerOptions):
        self.o = opts
        self.o.runs_dir = Path(opts.runs_dir)
        self.o.runs_dir.mkdir(parents=True, exist_ok=True)
        pj = Path(opts.plan_dir) / "plan.json"
        if not pj.exists() and (Path(opts.plan_dir) / "shapes.json").exists():
            pj = Path(opts.plan_dir) / "shapes.json"  # `size` before the main plan (search-v3 §3.11)
        self.plan_summary = json.loads(pj.read_text())
        if self.plan_summary.get("stage") == "frontier":
            opts.outputs = OUT.frontier_level(opts.outputs)
        opts.passes = bool(opts.passes or self.plan_summary.get("passes") is True)
        po = self.plan_summary.get("options") or {}
        self.root = _local_root(opts.root, po.get("root"), repo_root, "providers")
        self.data_root = _local_root(opts.data_root, po.get("data_root"),
                                     lambda: default_data_root(self.root), ".")
        self.prefixes = path_prefixes(po, self.root, self.data_root, Path(opts.plan_dir).resolve())
        self.relocated = any(old != new for old, new in self.prefixes)

    def _needs_relocation(self, lines: List[dict]) -> bool:
        """Whether any planned run config holds a path that relocation rewrites."""
        if not self.relocated:
            return False
        for l in lines:
            if l["status"] == "planned":
                cfg = tomllib.loads((Path(self.o.plan_dir) / l["toml"]).read_text())
                if relocate_paths(cfg, self.prefixes) != cfg:
                    return True
        return False

    # -- budget / reduction
    def _budget(self) -> dict:
        return self.plan_summary.get("budget") or {}

    def check_budget(self, lines, index) -> dict:
        b = self._budget()
        spsh = b.get("sec_per_sim_hour")
        default = float(spsh) if isinstance(spsh, (int, float)) else self.o.default_sec_per_sim_hour
        return budget_report(lines, index, self.o.runs_dir, b.get("cpu_hours"), default)

    def reduce_if_needed(self, lines, index) -> List[dict]:
        rep = self.check_budget(lines, index)
        self.o.log(f"budget: done {rep['done_s']:.0f}s + est {rep['remaining_est_s']:.0f}s "
                   f"({rep['unmeasured_runs']} unmeasured) vs {rep['budget_s']:.0f}s")
        if rep["fits"] or self.o.ignore_budget:
            return lines
        if self._needs_relocation(lines):
            # Re-planning here would write this host's paths into the TOMLs, changing every
            # planner key / run id: reduce where the plan was made (or run --ignore-budget).
            raise BudgetExceeded("over budget, and the plan was made on another host: apply the reduction "
                                 "rules there (python -m tools.planner run/budget) or pass --ignore-budget")
        failure_seen = any(e.get("status") == "ok" and (e.get("meta") or {}).get("mode") != "failure_free"
                           for e in index.values())
        if failure_seen:
            raise BudgetExceeded("over budget and failure results exist: reduction rules can no longer be applied")
        rules = self._budget().get("reduction_rules") or []
        from . import plan as P

        po = self.plan_summary.get("options") or {}
        for i in range(1, len(rules) + 1):
            opts = P.Options(**{k: (Path(v) if k in ("root", "data_root", "out", "timing_dir", "systems", "sizing",
                                                     "spotlab_bin") and v else v)
                                for k, v in po.items()
                                if k not in ("coverage", "pp_coverage", "data_dir", "allow_pending_rust")},
                             coverage=[Path(p) for p in po["coverage"]] if po.get("coverage") is not None else None,
                             pp_coverage=([Path(p) for p in po["pp_coverage"]]
                                          if po.get("pp_coverage") is not None else None))
            P.plan(Path(self.plan_summary["spec"]), opts, reduction=rules[:i])
            self.plan_summary = json.loads((Path(self.o.plan_dir) / "plan.json").read_text())
            lines = load_plan(self.o.plan_dir)
            rep = self.check_budget(lines, index)
            self.o.log(f"applied reduction rules[:{i}] -> {len(lines)} runs, est {rep['remaining_est_s']:.0f}s")
            if rep["fits"]:
                return lines
        raise BudgetExceeded(f"over budget after all {len(rules)} reduction rules: {rep}")

    # -- execution
    def _launch(self, line: dict, est_mb: float) -> _Running:
        key = line["planner_key"]
        work = self.o.runs_dir / ".work" / key
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        toml = (Path(self.o.plan_dir) / line["toml"]).resolve()
        original = None
        if self.relocated:
            raw = toml.read_text()
            cfg = tomllib.loads(raw)
            relocated = relocate_paths(cfg, self.prefixes)
            if relocated != cfg:
                original = raw
                toml = work / "relocated.toml"
                toml.write_text(tomli_w.dumps(relocated))
        err_f = open(work / "stderr.log", "w")
        try:
            proc = subprocess.Popen([str(Path(self.o.bin).resolve()), *OUT.outputs_args(self.o.outputs, self.o.passes),
                                     str(toml.resolve()), str(work.resolve())],
                                    stdout=subprocess.DEVNULL, stderr=err_f, cwd=str(self.o.cwd or self.root))
        except OSError:
            err_f.close()
            raise
        return _Running(line, proc, work, est_mb, time.time(), err_f, original)

    def _finish(self, r: _Running, rc: int) -> dict:
        r.err_f.close()
        line, key = r.line, r.line["planner_key"]
        meta = line["meta"]
        entry = {"planner_key": key, "meta": meta, "wall_s": time.time() - r.t0,
                 "plan_dir": str(Path(self.o.plan_dir).resolve()), "inputs": line.get("inputs")}
        stderr = (r.work / "stderr.log").read_text(errors="replace")
        if rc == 0 and (r.work / "manifest.json").exists():
            manifest = r.work / "manifest.json"
            m = json.loads(manifest.read_text())
            if r.original_config is not None:
                relocation_error = _restore_identity(r.work, m, r.original_config, key)
                if relocation_error:
                    rc = -1
                    stderr += f"\nerror: {relocation_error}\n"
                    (r.work / "stderr.log").write_text(stderr)
        if (rc == 0 and line.get("schema") == "run.v3" and (r.work / "manifest.json").exists()
                and m.get("run_id") != key):
            rc = -1
            stderr += f"\nerror: relocation_changed_id: {m.get('run_id')} != {key}\n"
            (r.work / "stderr.log").write_text(stderr)
        if rc == 0 and (r.work / "manifest.json").exists():
            run_id = m["run_id"]
            if m.get("candidate_id") != meta.get("candidate_key"):
                entry["warning"] = f"candidate_id {m.get('candidate_id')} != planner candidate_key {meta.get('candidate_key')}"
            status = m.get("status", "ok")
            if status == "ok" and meta.get("mode") == "failure_free":
                if "frontier" not in meta:
                    s = json.loads((r.work / "summary.json").read_text())
                    status = runtime_infeasible(s) or "ok"
                if status == "ok":
                    executed = r.work / ("relocated.toml" if r.original_config is not None else "run.toml")
                    if executed.is_file():
                        provider = tomllib.loads(executed.read_text()).get("provider")
                        if provider:
                            src = Path(self.o.cwd or self.root) / input_path(provider)
                            if src.is_file():
                                shutil.copyfile(src, r.work / "provider.toml")
            dest = self.o.runs_dir / run_id
            if dest.exists():
                shutil.rmtree(dest)
            r.work.rename(dest)
            entry.update(run_id=run_id if status == "ok" else None, dir=run_id, status=status,
                         reason="", outputs_level=OUT.run_level(dest))
            if self.o.outputs is not None and entry["outputs_level"] != self.o.outputs:
                entry["outputs_warning"] = (f"requested outputs level {self.o.outputs}, "
                                            f"the binary wrote {entry['outputs_level']}")
        else:
            status = classify_failure(stderr, meta.get("mode", ""))
            dest = self.o.runs_dir / "failed" / key
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            r.work.rename(dest)
            tail = stderr.strip().splitlines()[-5:]
            entry.update(run_id=None, dir=f"failed/{key}", status=status, reason=" | ".join(tail), exit_code=rc)
            (dest / "status.json").write_text(json.dumps(entry, indent=1, sort_keys=True) + "\n")
        append_index(self.o.runs_dir, entry)
        self.o.log(f"[{status}] {meta.get('mode')} rep {meta.get('rep')} {key} ({entry['wall_s']:.1f}s)")
        return entry

    def _execute(self, todo: List[dict], index: Dict[str, dict]) -> None:
        queue = list(todo)
        running: Dict[str, _Running] = {}
        while queue or running:
            m = measured(self.o.runs_dir, index)
            while queue and len(running) < self.o.workers:
                line = queue[0]
                if self._skip_infeasible(line, index):
                    queue.pop(0)
                    continue
                est = est_rss(m, line["meta"]["candidate_key"], self.o.default_rss_mb)
                used = sum(max(r.est_mb, _live_rss_mb(r.proc.pid)) for r in running.values())
                if running and used + est > self.o.mem_cap_mb:
                    break
                queue.pop(0)
                running[line["planner_key"]] = self._launch(line, est)
            time.sleep(self.o.poll_s)
            for k in list(running):
                r = running[k]
                rc = r.proc.poll()
                if rc is None and self.o.timeout_s and time.time() - r.t0 > self.o.timeout_s:
                    r.proc.kill()
                    rc = r.proc.wait()
                if rc is not None:
                    index[k] = self._finish(r, rc)
                    del running[k]

    def _skip_infeasible(self, line: dict, index: Dict[str, dict]) -> bool:
        meta = line["meta"]
        if meta["mode"] == "failure_free" or "frontier" in meta:
            return False
        for e in index.values():
            em = e.get("meta") or {}
            ff_cands = [em.get("candidate_key")] + [s.get("candidate_key") for s in em.get("ff_siblings") or []]
            if (em.get("mode") == "failure_free" and meta["candidate_key"] in ff_cands
                    and em.get("cell") == meta.get("ff_cell") and str(e.get("status", "")).startswith("infeasible")):
                entry = _skipped_entry(line["planner_key"], meta, e["status"], line.get("inputs"))
                append_index(self.o.runs_dir, entry)
                index[line["planner_key"]] = entry
                self.o.log(f"[{e['status']}] {meta['mode']} rep {meta['rep']} {line['planner_key']} (failure-free infeasible)")
                return True
        return False

    def _verify_inputs(self, lines: List[dict], cache: dict) -> None:
        for line in lines:
            if line["status"] != "planned":
                continue
            cfg = tomllib.loads((Path(self.o.plan_dir) / line["toml"]).read_text())
            line["schema"] = cfg.get("schema")
            relocated = relocate_paths(cfg, self.prefixes)
            line["inputs"] = snapshot_inputs(relocated, self.o.cwd or self.root, cache, line.get("inputs"))

    def run(self) -> dict:
        OUT.check_level(self.o.outputs)
        if not Path(self.o.bin).exists():
            raise FileNotFoundError(f"spotlab-run not found at {self.o.bin} (build: cargo build --profile sim -p spotlab --bin spotlab-run)")
        if expected := self.plan_summary.get("spotlab_run_sha256"):
            from .sizing import file_sha256

            if file_sha256(self.o.bin) != expected:
                raise BinaryMismatch(f"spotlab-run at {self.o.bin} has sha256 {file_sha256(self.o.bin)}, but the plan "
                                     f"was sized with {expected}: run with that binary, or re-size and re-plan")
        index_path = self.o.runs_dir / "index.jsonl"
        index_path.touch(exist_ok=True)
        index, trunc = _read_index(self.o.runs_dir, log=self.o.log)
        if trunc is not None:
            with open(index_path, "r+b") as f:
                f.truncate(trunc)
        lines = load_plan(self.o.plan_dir)
        content_cache: dict = {}
        self._verify_inputs(lines, content_cache)
        for line in lines:
            key = line["planner_key"]
            if key in index and _stale_field(line, index[key]):
                del index[key]
        sharded = self.o.shard is not None and self.o.shard[1] > 1
        if self.o.only not in (None, "failure_free", "failure"):
            raise ValueError(f"only must be 'failure_free' or 'failure', not {self.o.only!r}")
        if self.o.reps is not None:
            lines = select_reps(lines, self.o.reps)
            self.o.log(f"running replicates {sorted(self.o.reps)} only: {len(lines)} lines, no budget reduction")
        if sharded:
            lines = shard_lines(lines, self.o.shard)
            self.o.log("running a fixed shard: no budget reduction here (gate with --only and `budget`, docs/burst.md)")
        unsupported = [l for l in lines if l["status"] != "planned"]
        if unsupported:
            self.o.log(f"skipping {len(unsupported)} unsupported runs ({unsupported[0]['reason']})")

        def todo(mode_ff: bool):
            return [l for l in lines if l["status"] == "planned"
                    and (l["mode"] == "failure_free") == mode_ff and not is_done(index.get(l["planner_key"]), self.o.retry_errors, line=l)]

        ff = todo(True) if self.o.only != "failure" else []
        if ff:
            rep = self.check_budget(lines, index)
            if not rep["fits"] and rep["unmeasured_runs"] == 0 and not self.o.ignore_budget:
                self.o.log("warning: projected over budget before the pilot; continuing with failure-free runs")
            self._execute(ff, index)
        rest = todo(False) if self.o.only != "failure_free" else []
        if rest:
            if not sharded and self.o.only is None and self.o.reps is None:
                lines = self.reduce_if_needed(lines, index)
                self._verify_inputs(lines, content_cache)
            self._execute(todo(False), index)
        counts: Dict[str, int] = {}
        for l in lines:
            e = index.get(l["planner_key"])
            st = (e or {}).get("status", l["status"] if l["status"] != "planned" else "pending")
            st = st.split("(")[0]
            counts[st] = counts.get(st, 0) + 1
        rep = self.check_budget(lines, index)
        return {"counts": counts, "budget": rep}
