"""Run outputs v1 on the planner side (WP P; docs/design/outputs.md §6, §9; docs/schemas.md §6.7).

* `run_level`: a run dir's output level, read back from `outputs.json` (`legacy` if absent).
* `filtered_instance_events`: the `used_pools.v2` filter (D7) applied line by line, so the kept
  rows keep their original bytes and two files can be compared byte for byte after filtering.
* `relocation_map` / `unrelocate`: map host paths that a relocated execution echoed (e.g. into
  `manifest.json` `components`) back to the planned paths, so runs executed on different hosts
  compare equal.
* `compare_core` / `compare_run_dirs`: the semantic core-set comparison of two executions of one
  run (`merge-runs`, `backfill-outputs`). They return a list of differences (empty = same).
* `link_tree`: copy a run dir by hard links (`os.link`, a copy across filesystems).
* `backfill`: re-execute existing runs at a higher level and install the new output files only
  if the core set reproduces and the new outputs validate (§9).

Hard-linked run dirs share inodes with their source, so nothing here writes into an existing
file of a run dir: new files are staged in the backfill work dir (same filesystem) and moved in
with `os.replace`, which breaks the link.
"""
from __future__ import annotations

import concurrent.futures as cf
import errno
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import tomli_w

from tools.common import outputs_schema as S

LEVELS = S.LEVELS
LEVEL_RANK = S.LEVEL_RANK
CORE_FILES = S.CORE_FILES
SUMMARY_V1_KEYS = S.SUMMARY_V1_KEYS + S.SUMMARY_REPLICA_KEYS
OUTPUTS_JSON = "outputs.json"
# outputs.json keys that differ between two executions of the same run at the same level:
# `backfilled_from` and the producing binary's sha `spotlab` (as manifest `commits`; schemas §6.7.1).
OUTPUTS_JSON_VOLATILE = ("backfilled_from", "spotlab")
# All file names a level can write under any outputs schema; used to recognise stale output
# files on backfill (a re-run by a newer binary renames some: pp_replica_events -> replica_events).
OUTPUT_TABLE_FILES = tuple(S.all_table_files())
# The replica history: a lifecycle artifact written identically at every level (as
# `replica_events.parquet` by outputs.v3, `pp_replica_events.parquet` by outputs.v2).
REPLICA_HISTORY_FILES = tuple(sorted({S.table_file("replica_events", v)[0] for v in S.OUTPUTS_SCHEMAS}))


def check_level(level: Optional[str]) -> Optional[str]:
    if level is not None and level not in LEVELS:
        raise ValueError(f"outputs level must be one of {', '.join(LEVELS)}, not {level!r}")
    return level


def outputs_args(level: Optional[str], passes: bool = False) -> List[str]:
    """`spotlab-run` arguments for ``level``: none when unset, so old binaries keep working (D2);
    ``--passes`` adds the per-pass tables (schemas §6.7.9; never part of any id)."""
    return ([] if check_level(level) is None else ["--outputs", level]) + (["--passes"] if passes else [])


def spec_passes(spec: dict) -> bool:
    """A sweep spec's ``[outputs] passes`` switch (default false): its runs write the per-pass
    tables. Recorded in plan.json / shapes.json only when true (existing plans stay identical)."""
    v = (spec.get("outputs") or {}).get("passes", False)
    if not isinstance(v, bool):
        raise ValueError(f"[outputs] passes must be a boolean, got {v!r}")
    return v


def run_has_passes(run_dir: Path) -> bool:
    """The run was written with the per-pass tables (outputs.json ``"passes": true``)."""
    try:
        return ((read_outputs_json(run_dir) or {}).get("passes")) is True
    except (OSError, ValueError):
        return False


def frontier_level(level: Optional[str]) -> str:
    if check_level(level) == "minimal":
        raise ValueError("frontier mode requires --outputs standard or full for per-request latency")
    return level or "standard"


def _load_obj(p: Path) -> dict:
    """A JSON file that must hold an object (ValueError otherwise, incl. unparsable)."""
    o = json.loads(Path(p).read_text())
    if not isinstance(o, dict):
        raise ValueError(f"{Path(p).name}: not a JSON object")
    return o


def read_outputs_json(run_dir: Path) -> Optional[dict]:
    p = Path(run_dir) / OUTPUTS_JSON
    return _load_obj(p) if p.is_file() else None


def run_level(run_dir: Path) -> str:
    """`outputs.json.level`, or ``legacy`` when the run has no (readable) outputs.json."""
    try:
        o = read_outputs_json(run_dir)
    except (OSError, ValueError):
        return "legacy"
    lvl = (o or {}).get("level")
    return lvl if lvl in LEVELS else "legacy"


# ------------------------------------------------------------------------------ D7 filter
def _jsonl_lines(path: Path) -> List[bytes]:
    return [l for l in Path(path).read_bytes().splitlines(keepends=True) if l.strip()]


def filtered_instance_events(events: Path, instances: Path) -> bytes:
    """`instance_events.jsonl` after `used_pools.v2` (`outputs_schema.filter_instance_events`),
    keeping each kept row's original bytes. Idempotent, so a v1 file filters to itself."""
    lines = _jsonl_lines(events)
    rows = [json.loads(l) for l in lines]
    insts = [json.loads(l) for l in _jsonl_lines(instances)] if Path(instances).is_file() else []
    kept = {id(r) for r in S.filter_instance_events(rows, insts)}
    return b"".join(l if l.endswith(b"\n") else l + b"\n" for l, r in zip(lines, rows) if id(r) in kept)


# ------------------------------------------------------------------------------ relocation
def relocation_map(original: dict, executed: dict) -> Dict[str, str]:
    """``{executed path: planned path}`` from the config leaves that relocation changed: matching
    TOML leaves (same key path) whose values differ, are both absolute and share the basename.
    `spotlab-run` echoes config paths verbatim, so exact strings suffice; nothing is guessed from
    prefixes. ValueError if an executed string maps to two planned ones, or if a planned string
    is itself remapped (so applying the map twice equals applying it once)."""
    out: Dict[str, str] = {}

    def walk(o, e):
        if isinstance(o, dict) and isinstance(e, dict):
            for k in sorted(o.keys() & e.keys()):
                walk(o[k], e[k])
        elif isinstance(o, list) and isinstance(e, list) and len(o) == len(e):
            for x, y in zip(o, e):
                walk(x, y)
        elif (isinstance(o, str) and isinstance(e, str) and o != e and o.startswith("/") and e.startswith("/")
              and Path(o).name == Path(e).name):
            if out.setdefault(e, o) != o:
                raise ValueError(f"relocation: {e} stands for both {out[e]} and {o}")

    walk(original, executed)
    for e, o in out.items():
        if out.get(o, o) != o:
            raise ValueError(f"relocation: planned path {o} is itself relocated to {out[o]} (not idempotent)")
    return out


def unrelocate(value, mapping: Dict[str, str]):
    """``value`` (parsed JSON) with string values equal to an executed path replaced by the planned
    one (exact match only; keys and other strings untouched). Idempotent for a `relocation_map`."""
    if not mapping:
        return value
    if isinstance(value, dict):
        return {k: unrelocate(v, mapping) for k, v in value.items()}
    if isinstance(value, list):
        return [unrelocate(v, mapping) for v in value]
    if isinstance(value, str):
        return mapping.get(value, value)
    return value


def run_dir_relocation(run_dir: Path) -> Dict[str, str]:
    """The relocation map of a run dir executed from `relocated.toml` (kept next to the planned
    `run.toml` by the runner and by backfill); {} when it was not relocated."""
    rel, toml = Path(run_dir) / "relocated.toml", Path(run_dir) / "run.toml"
    if not (rel.is_file() and toml.is_file()):
        return {}
    return relocation_map(tomllib.loads(toml.read_text()), tomllib.loads(rel.read_text()))


# ------------------------------------------------------------------------------ comparison
def _spotlab_sha(manifest: dict) -> Optional[str]:
    c = manifest.get("commits")
    return c.get("spotlab") if isinstance(c, dict) else None


def _comparable_manifest(run_dir: Path) -> dict:
    m = _load_obj(Path(run_dir) / "manifest.json")
    m = unrelocate(m, run_dir_relocation(run_dir))
    m.pop("relocated", None)
    return m


def compare_core(a: Path, b: Path, level_a: Optional[str] = None, level_b: Optional[str] = None) -> List[str]:
    """Differences in the core set of two run dirs (design §6, schemas §6.7.1). Empty = same.
    `manifest.json` paths echoed from a relocated execution are mapped back to the planned ones."""
    a, b = Path(a), Path(b)
    la = level_a or run_level(a)
    lb = level_b or run_level(b)
    diffs: List[str] = []
    for name in CORE_FILES:
        pa, pb = a / name, b / name
        if pa.is_file() != pb.is_file():
            diffs.append(f"{name}: present in {'first' if pa.is_file() else 'second'} only")
            continue
        if not pa.is_file():
            continue
        try:
            if name == "instance_events.jsonl":
                same = (filtered_instance_events(pa, a / "instances.jsonl")
                        == filtered_instance_events(pb, b / "instances.jsonl"))
            elif name == "summary.json":
                sa, sb = _load_obj(pa), _load_obj(pb)
                if "legacy" in (la, lb):
                    for k in SUMMARY_V1_KEYS:
                        sa.pop(k, None)
                        sb.pop(k, None)
                same = sa == sb
            elif name == "manifest.json":
                ma, mb = _comparable_manifest(a), _comparable_manifest(b)
                if _spotlab_sha(ma) != _spotlab_sha(mb):
                    for k in ("commits", "il_patches"):
                        ma.pop(k, None)
                        mb.pop(k, None)
                same = ma == mb
            else:
                same = pa.read_bytes() == pb.read_bytes()
        except (ValueError, TypeError, AttributeError, KeyError, tomllib.TOMLDecodeError) as e:
            diffs.append(f"{name}: unreadable ({type(e).__name__}: {e})")
            continue
        if not same:
            diffs.append(f"{name}: differs")
    for name in REPLICA_HISTORY_FILES:
        ha, hb = a / name, b / name
        if la != "legacy" and lb != "legacy" and ha.is_file() != hb.is_file():
            diffs.append(f"{name}: present in one run only")
        elif ha.is_file() and hb.is_file() and ha.read_bytes() != hb.read_bytes():
            diffs.append(f"{name}: differs")
    return diffs


def _listed_outputs(run_dir: Path) -> set:
    try:
        files = (read_outputs_json(run_dir) or {}).get("files")
    except (OSError, ValueError):
        return set()
    return set(files) if isinstance(files, dict) else set()


def compare_run_dirs(a: Path, b: Path, volatile: Sequence[str] = ()) -> List[str]:
    """Differences between two run dirs of one planner key (merge-runs). The core set must match;
    every output file listed in a side's `outputs.json` must exist there; output files are
    compared by bytes only at equal levels (`outputs.json` parsed, minus `OUTPUTS_JSON_VOLATILE`);
    any other file that is not ``volatile`` is a conflict (also an `outputs.json` that does not
    parse to a valid level). Empty = the same run."""
    a, b = Path(a), Path(b)
    la, lb = run_level(a), run_level(b)
    diffs = compare_core(a, b, la, lb)
    vol = set(volatile)

    def files(d: Path) -> set:
        return {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and p.name not in vol}

    fa, fb = files(a), files(b)
    oa = _listed_outputs(a) | ({OUTPUTS_JSON} if la != "legacy" else set())
    ob = _listed_outputs(b) | ({OUTPUTS_JSON} if lb != "legacy" else set())
    core = set(CORE_FILES)
    for side, fs, outs in (("first", fa, oa), ("second", fb, ob)):
        for rel in sorted(fs - core - outs):
            diffs.append(f"{rel}: unknown file in {side} run dir (neither core, nor a listed output, nor volatile)")
        for rel in sorted(outs - fs):
            diffs.append(f"{rel}: listed in outputs.json but missing in {side} run dir")
    if la == lb and la != "legacy":
        for rel in sorted(((fa & oa) | (fb & ob)) - set(REPLICA_HISTORY_FILES)):
            if (rel in fa) != (rel in fb):
                diffs.append(f"{rel}: present in {'first' if rel in fa else 'second'} only (same level {la})")
            elif rel == OUTPUTS_JSON:
                try:
                    ja, jb = _load_obj(a / rel), _load_obj(b / rel)
                except ValueError as e:
                    diffs.append(f"{rel}: unreadable ({e})")
                    continue
                for k in OUTPUTS_JSON_VOLATILE:
                    ja.pop(k, None)
                    jb.pop(k, None)
                if ja != jb:
                    diffs.append(f"{rel}: differs")
            elif (a / rel).read_bytes() != (b / rel).read_bytes():
                diffs.append(f"{rel}: differs (same level {la})")
    return diffs


# ------------------------------------------------------------------------------ hard links
def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError as e:
        if e.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        shutil.copy2(src, dst)


def link_tree(src: Path, dst: Path) -> None:
    """`shutil.copytree` by hard links (design §4), falling back to a copy across filesystems."""
    shutil.copytree(src, dst, symlinks=True, copy_function=_link_or_copy)


# ------------------------------------------------------------------------------ backfill
def _plan_spec_path(pj: dict, prefixes: list, root: Optional[Path]) -> Path:
    """plan.json `spec` on this host: relocated when absolute, else relative to ``root``."""
    p = Path(pj["spec"])
    if p.is_absolute():
        from .runner import relocate_paths  # noqa: PLC0415

        return Path(relocate_paths(str(p), prefixes)) if prefixes else p
    return (Path(root) if root else Path.cwd()) / p


def headline_keys(plan_dir: Path, index: Dict[str, dict], spec_path: Optional[Path] = None,
                  prefixes: Sequence[tuple] = (), root: Optional[Path] = None) -> set:
    """Planner keys of the runs of headline cells: non-alternative plan cells (plan.json `cells`)
    matched by the spec's `[robustness].headline_cells` selectors (as `plan.cells.mark_headline`).
    A run belongs to a cell through its `meta.cell`, which is the cell key (long horizon), its
    `ff_cell` (failure-free) or its `ec_cell` / `ec_base_cell` (event-conditioned)."""
    from .plan.cells import _matches  # noqa: PLC0415 (heavy import, only for --select headline)

    pj = _load_obj(Path(plan_dir) / "plan.json")
    spec_path = Path(spec_path) if spec_path else _plan_spec_path(pj, list(prefixes), root)
    spec = tomllib.loads(spec_path.read_text())
    sels = (spec.get("robustness") or {}).get("headline_cells") or []
    if not sels:
        raise ValueError(f"{spec_path}: no [robustness].headline_cells")

    class _C:  # the attribute plan.cells._matches reads
        def __init__(self, axes):
            self.axes = axes

    cells = set()
    for c in pj.get("cells") or []:
        if not c.get("alt") and any(_matches(_C(c.get("axes") or {}), s) for s in sels):
            cells |= {c.get(k) for k in ("key", "ff_cell", "ec_cell", "ec_base_cell")} - {None}
    return {k for k, e in index.items() if (e.get("meta") or {}).get("cell") in cells}


def _new_spotlab(work: Path) -> Optional[str]:
    try:
        o = read_outputs_json(work) or {}
        return o.get("spotlab") or _spotlab_sha(_load_obj(work / "manifest.json"))
    except (OSError, ValueError):
        return None


def install_backfill(run_dir: Path, work: Path) -> List[str]:
    """Install the backfilled outputs of ``work`` (a verified, validated re-execution on the same
    filesystem) into ``run_dir``. Everything is staged in ``work`` first (filtered
    `instance_events.jsonl`, `outputs.json` with `backfilled_from`); then the old `outputs.json`
    is removed (a run dir with output tables but no outputs.json = an interrupted backfill: it
    reads as legacy, conflicts in merge-runs, and a rerun of backfill repairs it), the listed
    tables, `summary.json` and `instance_events.jsonl` are moved in, tables of the old level that
    the new one does not write are removed, and `outputs.json` is moved in last (the commit point). `manifest.json`,
    `run.toml` and the index stay as they are. Returns the files installed."""
    run_dir, work = Path(run_dir), Path(work)
    new = read_outputs_json(work)
    old_manifest = _load_obj(run_dir / "manifest.json")
    listed = list((new.get("files") or {}).keys())
    (work / "instance_events.jsonl").write_bytes(
        filtered_instance_events(work / "instance_events.jsonl", work / "instances.jsonl"))
    new["backfilled_from"] = {"old_spotlab": _spotlab_sha(old_manifest), "new_spotlab": _new_spotlab(work)}
    (work / OUTPUTS_JSON).write_text(json.dumps(new, indent=2, sort_keys=True) + "\n")
    (run_dir / OUTPUTS_JSON).unlink(missing_ok=True)
    moved = listed + ["summary.json", "instance_events.jsonl"]
    for name in moved:
        os.replace(work / name, run_dir / name)
    for name in OUTPUT_TABLE_FILES:  # tables the new level does not write, just before the commit point
        if name not in listed and (run_dir / name).exists():
            (run_dir / name).unlink()
    os.replace(work / OUTPUTS_JSON, run_dir / OUTPUTS_JSON)  # the single commit point
    return moved + [OUTPUTS_JSON]


def _execute(bin_path: Path, run_dir: Path, work: Path, level: str, prefixes: list, cwd: Path,
             timeout_s: Optional[float]) -> Optional[str]:
    """Re-executes ``run_dir/run.toml`` into ``work`` at ``level``; returns an error or None."""
    from . import runner as R  # noqa: PLC0415 (runner imports this module)
    from .ids import input_path

    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    original = (run_dir / "run.toml").read_text()
    cfg = tomllib.loads(original)
    toml = run_dir / "run.toml"
    relocated = R.relocate_paths(cfg, prefixes) if prefixes else cfg
    if relocated != cfg:
        toml = work / "relocated.toml"
        toml.write_text(tomli_w.dumps(relocated))
    # A run written with the per-pass tables keeps them at the new level.
    cmd = [str(Path(bin_path).resolve()), *outputs_args(level, run_has_passes(run_dir)), str(toml.resolve()),
           str(work.resolve())]
    try:
        with open(work / "stderr.log", "w") as err:
            rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err, cwd=str(cwd), timeout=timeout_s).returncode
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout_s}s"
    if rc != 0 or not (work / "manifest.json").is_file():
        tail = (work / "stderr.log").read_text(errors="replace").strip().splitlines()[-5:]
        return f"spotlab-run exited {rc}: {' | '.join(tail)}"
    if toml.name == "relocated.toml":
        expected = _load_obj(run_dir / "manifest.json").get("run_id")
        err = R._restore_identity(work, _load_obj(work / "manifest.json"), original, expected)
        if err:
            return err
    if (run_dir / "provider.toml").is_file() and not (work / "provider.toml").is_file():
        provider = relocated.get("provider")
        src = Path(cwd) / input_path(provider) if provider else None
        if src is not None and src.is_file():
            shutil.copyfile(src, work / "provider.toml")
    got = run_level(work)
    if got != level:
        return f"the binary wrote outputs level {got!r}, not {level!r} (does it support --outputs?)"
    errs = S.validate_run_dir(work)
    if errs:
        return f"new outputs fail validation ({len(errs)}): {'; '.join(errs[:3])}"
    return None


def backfill(runs_dir: Path, bin_path: Path, level: str, *, plan_dir: Optional[Path] = None,
             root: Optional[Path] = None, data_root: Optional[Path] = None, keys: Optional[Iterable[str]] = None,
             select: Optional[str] = None, spec: Optional[Path] = None, workers: int = 1,
             timeout_s: Optional[float] = None, keep_scratch: bool = False, dry_run: bool = False,
             log: Callable[[str], None] = lambda s: None) -> dict:
    """`backfill-outputs` (design §9). For each selected `ok` run below ``level``, re-execute its
    `run.toml` into `<runs>/.backfill/<planner_key>/`. Only if the new outputs validate
    (`validate_run_dir`) and the core set reproduces (`compare_core`) are they installed
    (`install_backfill`). On a mismatch or an error the run dir is not touched and the run is
    reported; one run's failure never stops the batch. Never plans or ranks, so the sizing.json
    binary pin does not apply. ``keys`` are planner keys or run ids; ``select`` is ``headline``.
    The plan dir (relocation, `--select`) is ``plan_dir``, else the one the entries record, else
    `<runs>/../plan`."""
    from . import runner as R  # noqa: PLC0415

    check_level(level)
    if level is None:
        raise ValueError("backfill needs an outputs level")
    runs_dir = Path(runs_dir).resolve()
    if not (runs_dir / "index.jsonl").is_file():
        raise FileNotFoundError(f"{runs_dir}: no index.jsonl (not a runs dir)")
    if not Path(bin_path).exists():
        raise FileNotFoundError(f"spotlab-run not found at {bin_path}")
    index = R.read_index(runs_dir, log=log)
    if plan_dir is None:
        recorded = sorted({Path(e["plan_dir"]).resolve() for e in index.values()
                           if e.get("plan_dir") and (Path(e["plan_dir"]) / "plan.json").is_file()})
        if len(recorded) > 1:
            raise ValueError(f"entries reference multiple plan dirs ({', '.join(map(str, recorded))}); pass --plan")
        if recorded:
            plan_dir = recorded[0]
        elif (runs_dir.parent / "plan" / "plan.json").is_file():
            plan_dir = (runs_dir.parent / "plan").resolve()
    if plan_dir is not None:
        rn = R.Runner(R.RunnerOptions(plan_dir=Path(plan_dir), runs_dir=runs_dir, bin=Path(bin_path),
                                      root=root, data_root=data_root, log=log))
        prefixes, cwd = (rn.prefixes if rn.relocated else []), rn.root
    else:
        from tools.paths import repo_root  # noqa: PLC0415

        if data_root is not None or root is not None:
            log("warning: no plan dir: --root only sets the working dir, --data-root is ignored, no relocation")
        prefixes, cwd = [], Path(root).resolve() if root else repo_root()

    selected = {k: e for k, e in index.items() if e.get("status") == "ok" and e.get("dir") and e.get("run_id")}
    if keys is not None:
        want = set(keys)
        by_run = {e["run_id"]: k for k, e in selected.items()}
        unknown = sorted(w for w in want if w not in selected and w not in by_run)
        if unknown:
            raise ValueError(f"{len(unknown)} key(s) are not ok runs in {runs_dir}: {', '.join(unknown[:5])}")
        chosen = {by_run.get(w, w) for w in want}
        selected = {k: e for k, e in selected.items() if k in chosen}
    if select == "headline":
        if plan_dir is None:
            raise ValueError("--select headline needs --plan")
        heads = headline_keys(plan_dir, selected, spec, prefixes, cwd)
        selected = {k: e for k, e in selected.items() if k in heads}
    elif select is not None:
        raise ValueError(f"unknown selection {select!r} (supported: headline; pass other sets with --keys)")

    results: Dict[str, dict] = {}
    todo = []
    for k in sorted(selected):
        d = runs_dir / selected[k]["dir"]
        cur = run_level(d)
        if LEVEL_RANK[cur] >= LEVEL_RANK[level]:
            results[k] = {"status": "skipped", "level": cur}
        else:
            todo.append((k, d, cur))
    if dry_run:
        for k, _, cur in todo:
            results[k] = {"status": "would_backfill", "level": cur}
        return _report(results, level)

    scratch = runs_dir / ".backfill"

    def one(item):
        k, d, cur = item
        work = scratch / k
        try:
            err = _execute(Path(bin_path), d, work, level, prefixes, cwd, timeout_s)
            if err:
                res = {"status": "error", "level": cur, "error": err}
            else:
                diffs = compare_core(d, work, cur, level)
                if diffs:
                    res = {"status": "mismatch", "level": cur, "diffs": diffs}
                else:
                    install_backfill(d, work)
                    res = {"status": "backfilled", "level": level, "from_level": cur}
        except Exception as e:  # noqa: BLE001 (one run's failure must not stop the batch)
            res = {"status": "error", "level": run_level(d), "error": f"{type(e).__name__}: {e}"}
        if keep_scratch and res["status"] != "backfilled":
            res["scratch"] = str(work)
        elif work.exists():
            shutil.rmtree(work, ignore_errors=True)
        log(f"[{res['status']}] {k} ({cur} -> {level})" + (f": {res.get('error') or '; '.join(res['diffs'])}"
                                                          if res["status"] in ("error", "mismatch") else ""))
        return k, res

    if todo:
        scratch.mkdir(exist_ok=True)
        with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            for k, res in ex.map(one, todo):
                results[k] = res
        if scratch.exists() and not any(scratch.iterdir()):
            scratch.rmdir()
    return _report(results, level)


def _report(results: Dict[str, dict], level: str) -> dict:
    counts: Dict[str, int] = {}
    for r in results.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"level": level, "counts": counts,
            "runs": {k: r for k, r in sorted(results.items()) if r["status"] not in ("skipped",)}}
