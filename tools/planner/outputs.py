"""Run outputs v1 on the planner side (WP P; docs/design/outputs.md §6, §9; docs/schemas.md §6.7).

* `run_level`: a run dir's output level, read back from `outputs.json` (`legacy` if absent).
* `filtered_instance_events`: the `used_pools.v2` filter (D7) applied line by line, so the kept
  rows keep their original bytes and two files can be compared byte for byte after filtering.
* `compare_core` / `compare_run_dirs`: the semantic core-set comparison of two executions of one
  run (`merge-runs`, `backfill-outputs`). They return a list of differences (empty = same).
* `link_tree`: copy a run dir by hard links (`os.link`, a copy across filesystems).
* `backfill`: re-execute existing runs at a higher level and install the new output files only
  if the core set reproduces (§9).

Hard-linked run dirs share inodes with their source, so nothing here writes into an existing
file: files are replaced (`os.replace` of a sibling temp file), which breaks the link.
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
SUMMARY_V1_KEYS = S.SUMMARY_V1_KEYS
OUTPUTS_JSON = "outputs.json"
# outputs.json keys that differ between two executions of the same run at the same level:
# `backfilled_from` (schemas §6.7.1) and the producing binary's sha (as manifest `commits`).
OUTPUTS_JSON_VOLATILE = ("backfilled_from", "spotlab")
# All file names a level can write (TABLES); used to recognise stale output files on backfill.
OUTPUT_TABLE_FILES = tuple(f for f, _ in S.TABLES.values())


def check_level(level: Optional[str]) -> Optional[str]:
    if level is not None and level not in LEVELS:
        raise ValueError(f"outputs level must be one of {', '.join(LEVELS)}, not {level!r}")
    return level


def outputs_args(level: Optional[str]) -> List[str]:
    """`spotlab-run` arguments for ``level``: none when unset, so old binaries keep working (D2)."""
    return [] if check_level(level) is None else ["--outputs", level]


def read_outputs_json(run_dir: Path) -> Optional[dict]:
    p = Path(run_dir) / OUTPUTS_JSON
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def run_level(run_dir: Path) -> str:
    """`outputs.json.level`, or ``legacy`` when the run has no outputs.json (an older binary)."""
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
    out = b"".join(l if l.endswith(b"\n") else l + b"\n" for l, r in zip(lines, rows) if id(r) in kept)
    return out


# ------------------------------------------------------------------------------ comparison
def _spotlab_sha(manifest: dict) -> Optional[str]:
    return (manifest.get("commits") or {}).get("spotlab")


def _load_json(p: Path):
    return json.loads(Path(p).read_text())


def compare_core(a: Path, b: Path, level_a: Optional[str] = None, level_b: Optional[str] = None) -> List[str]:
    """Differences in the core set of two run dirs (design §6, schemas §6.7.1). Empty = same."""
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
                sa, sb = _load_json(pa), _load_json(pb)
                if "legacy" in (la, lb):
                    for k in SUMMARY_V1_KEYS:
                        sa.pop(k, None)
                        sb.pop(k, None)
                same = sa == sb
            elif name == "manifest.json":
                ma, mb = _load_json(pa), _load_json(pb)
                ma.pop("relocated", None)
                mb.pop("relocated", None)
                if _spotlab_sha(ma) != _spotlab_sha(mb):
                    for k in ("commits", "il_patches"):
                        ma.pop(k, None)
                        mb.pop(k, None)
                same = ma == mb
            else:
                same = pa.read_bytes() == pb.read_bytes()
        except ValueError as e:
            diffs.append(f"{name}: unparsable ({e})")
            continue
        if not same:
            diffs.append(f"{name}: differs")
    return diffs


def _listed_outputs(run_dir: Path) -> set:
    try:
        o = read_outputs_json(run_dir) or {}
    except (OSError, ValueError):
        return set()
    return set((o.get("files") or {}).keys())


def compare_run_dirs(a: Path, b: Path, volatile: Sequence[str] = ()) -> List[str]:
    """Differences between two run dirs of one planner key (merge-runs). The core set must match;
    output files (`outputs.json` and the tables it lists) are compared by bytes only at equal
    levels (`outputs.json` parsed, minus `OUTPUTS_JSON_VOLATILE`); any other file that is not
    ``volatile`` is a conflict. Empty = the same run."""
    a, b = Path(a), Path(b)
    la, lb = run_level(a), run_level(b)
    diffs = compare_core(a, b, la, lb)
    vol = set(volatile)

    def files(d: Path) -> set:
        return {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and p.name not in vol}

    fa, fb = files(a), files(b)
    oa, ob = _listed_outputs(a) | {OUTPUTS_JSON}, _listed_outputs(b) | {OUTPUTS_JSON}
    core = set(CORE_FILES)
    for side, fs, outs in (("first", fa, oa), ("second", fb, ob)):
        for rel in sorted(fs - core - outs):
            diffs.append(f"{rel}: unknown file in {side} run dir (neither core, nor a listed output, nor volatile)")
    if la == lb:
        for rel in sorted((fa & oa) | (fb & ob)):
            if (rel in fa) != (rel in fb):
                diffs.append(f"{rel}: present in {'first' if rel in fa else 'second'} only (same level {la})")
            elif rel == OUTPUTS_JSON:
                ja, jb = _load_json(a / rel), _load_json(b / rel)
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


def _replace_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _replace_file(src: Path, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------ backfill
def headline_keys(plan_dir: Path, index: Dict[str, dict], spec_path: Optional[Path] = None) -> set:
    """Planner keys of runs in headline cells: non-alternative plan cells (plan.json `cells`)
    matched by the spec's `[robustness].headline_cells` selectors (as `plan.cells.mark_headline`)."""
    from .plan.cells import _matches  # noqa: PLC0415 (heavy import, only for --select headline)

    pj = _load_json(Path(plan_dir) / "plan.json")
    spec_path = Path(spec_path or pj["spec"])
    spec = tomllib.loads(spec_path.read_text())
    sels = (spec.get("robustness") or {}).get("headline_cells") or []
    if not sels:
        raise ValueError(f"{spec_path}: no [robustness].headline_cells")

    class _C:  # the attribute plan.cells._matches reads
        def __init__(self, axes):
            self.axes = axes

    heads = {c["key"] for c in pj.get("cells") or [] if not c.get("alt") and any(_matches(_C(c.get("axes") or {}), s)
                                                                              for s in sels)}
    return {k for k, e in index.items() if (e.get("meta") or {}).get("cell") in heads}


def _new_spotlab(work: Path) -> Optional[str]:
    try:
        o = read_outputs_json(work) or {}
        return o.get("spotlab") or _spotlab_sha(_load_json(work / "manifest.json"))
    except (OSError, ValueError):
        return None


def install_backfill(run_dir: Path, work: Path) -> List[str]:
    """Install the backfilled outputs of ``work`` (a verified re-execution) into ``run_dir``:
    the listed output files, the new `summary.json` and the filtered `instance_events.jsonl`,
    then `outputs.json` (last; it marks the level) with `backfilled_from`. `manifest.json`,
    `run.toml` and the index stay as they are. Returns the files written."""
    run_dir, work = Path(run_dir), Path(work)
    new = read_outputs_json(work)
    old_manifest = _load_json(run_dir / "manifest.json")
    listed = list((new.get("files") or {}).keys())
    written = []
    for name in listed:
        _replace_file(work / name, run_dir / name)
        written.append(name)
    for name in OUTPUT_TABLE_FILES:  # tables of the old level the new one does not write
        if name not in listed and (run_dir / name).exists():
            (run_dir / name).unlink()
    _replace_file(work / "summary.json", run_dir / "summary.json")
    _replace_bytes(run_dir / "instance_events.jsonl",
                   filtered_instance_events(work / "instance_events.jsonl", work / "instances.jsonl"))
    new["backfilled_from"] = {"old_spotlab": _spotlab_sha(old_manifest), "new_spotlab": _new_spotlab(work)}
    _replace_bytes(run_dir / OUTPUTS_JSON, (json.dumps(new, indent=2, sort_keys=True) + "\n").encode())
    return written + ["summary.json", "instance_events.jsonl", OUTPUTS_JSON]


def _execute(bin_path: Path, run_dir: Path, work: Path, level: str, prefixes: list, cwd: Path,
             timeout_s: Optional[float]) -> Optional[str]:
    """Re-executes ``run_dir/run.toml`` into ``work`` at ``level``; returns an error or None."""
    from . import runner as R  # noqa: PLC0415 (runner imports this module)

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
    cmd = [str(Path(bin_path).resolve()), *outputs_args(level), str(toml.resolve()), str(work.resolve())]
    try:
        with open(work / "stderr.log", "w") as err:
            rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err, cwd=str(cwd), timeout=timeout_s).returncode
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout_s}s"
    if rc != 0 or not (work / "manifest.json").is_file():
        tail = (work / "stderr.log").read_text(errors="replace").strip().splitlines()[-5:]
        return f"spotlab-run exited {rc}: {' | '.join(tail)}"
    if toml.name == "relocated.toml":
        err = R._restore_identity(work, _load_json(work / "manifest.json"), original)
        if err:
            return err
    if (run_dir / "provider.toml").is_file() and not (work / "provider.toml").is_file():
        provider = relocated.get("provider")
        src = Path(cwd) / provider if provider else None
        if src is not None and src.is_file():
            shutil.copyfile(src, work / "provider.toml")
    got = run_level(work)
    if got != level:
        return f"the binary wrote outputs level {got!r}, not {level!r} (does it support --outputs?)"
    return None


def backfill(runs_dir: Path, bin_path: Path, level: str, *, plan_dir: Optional[Path] = None,
             root: Optional[Path] = None, data_root: Optional[Path] = None, keys: Optional[Iterable[str]] = None,
             select: Optional[str] = None, spec: Optional[Path] = None, workers: int = 1,
             timeout_s: Optional[float] = None, keep_scratch: bool = False, dry_run: bool = False,
             log: Callable[[str], None] = lambda s: None) -> dict:
    """`backfill-outputs` (design §9). For each selected `ok` run below ``level``, re-execute its
    `run.toml` into `<runs>/.backfill/<planner_key>/` and, if the core set reproduces
    (`compare_core`), install the new outputs (`install_backfill`). On a mismatch or an error
    nothing changes and the run is reported. Never plans or ranks, so the sizing.json binary pin
    does not apply. ``keys`` are planner keys or run ids; ``select`` is ``headline``."""
    from . import runner as R  # noqa: PLC0415

    check_level(level)
    if level is None:
        raise ValueError("backfill needs an outputs level")
    runs_dir = Path(runs_dir).resolve()
    if not Path(bin_path).exists():
        raise FileNotFoundError(f"spotlab-run not found at {bin_path}")
    index = R.read_index(runs_dir, log=log)
    if plan_dir is None:
        recorded = sorted({e["plan_dir"] for e in index.values()
                           if e.get("plan_dir") and (Path(e["plan_dir"]) / "plan.json").is_file()})
        plan_dir = Path(recorded[0]) if len(recorded) == 1 else None
    if plan_dir is not None:
        rn = R.Runner(R.RunnerOptions(plan_dir=Path(plan_dir), runs_dir=runs_dir, bin=Path(bin_path),
                                      root=root, data_root=data_root, log=log))
        prefixes, cwd = (rn.prefixes if rn.relocated else []), rn.root
    else:
        from tools.paths import repo_root  # noqa: PLC0415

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
        heads = headline_keys(plan_dir, selected, spec)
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
        if keep_scratch and res["status"] != "backfilled":
            res["scratch"] = str(work)
        elif work.exists():
            shutil.rmtree(work)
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
