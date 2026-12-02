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

import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

DEFAULT_BIN = "bin/spotlab-run"  # relative to a checkout (tools/cargo_shared.sh copies builds there)

INFEASIBLE_PATTERNS = [
    (re.compile(r"do not pack|must divide", re.I), "packing"),
    (re.compile(r"out of memory|\boom\b|does not fit|kv capacity|exceeds (the )?kv", re.I), "oom"),
]


class BudgetExceeded(Exception):
    pass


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


# ------------------------------------------------------------------------------ plan / index
def load_plan(plan_dir: Path) -> List[dict]:
    return [json.loads(l) for l in (Path(plan_dir) / "plan.jsonl").read_text().splitlines() if l.strip()]


def read_index(runs_dir: Path) -> Dict[str, dict]:
    p = Path(runs_dir) / "index.jsonl"
    out: Dict[str, dict] = {}
    if p.exists():
        for l in p.read_text().splitlines():
            if l.strip():
                e = json.loads(l)
                out[e["planner_key"]] = e
    return out


def append_index(runs_dir: Path, entry: dict) -> None:
    with open(Path(runs_dir) / "index.jsonl", "a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def is_done(e: Optional[dict], retry_errors: bool) -> bool:
    if not e:
        return False
    st = e.get("status", "")
    return st == "ok" or st.startswith("infeasible") or (st == "error" and not retry_errors)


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


class Runner:
    def __init__(self, opts: RunnerOptions):
        self.o = opts
        self.o.runs_dir = Path(opts.runs_dir)
        self.o.runs_dir.mkdir(parents=True, exist_ok=True)
        pj = Path(opts.plan_dir) / "plan.json"
        if not pj.exists() and (Path(opts.plan_dir) / "shapes.json").exists():
            pj = Path(opts.plan_dir) / "shapes.json"  # `size` before the main plan (search-v3 §3.11)
        self.plan_summary = json.loads(pj.read_text())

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
                                for k, v in po.items() if k != "coverage"},
                             coverage=[Path(p) for p in po["coverage"]] if po.get("coverage") is not None else None)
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
        err_f = open(work / "stderr.log", "w")
        proc = subprocess.Popen([str(Path(self.o.bin).resolve()), str(toml), str(work.resolve())],
                                stdout=subprocess.DEVNULL, stderr=err_f, cwd=str(self.o.cwd or Path.cwd()))
        return _Running(line, proc, work, est_mb, time.time(), err_f)

    def _finish(self, r: _Running, rc: int) -> dict:
        r.err_f.close()
        line, key = r.line, r.line["planner_key"]
        meta = line["meta"]
        entry = {"planner_key": key, "meta": meta, "wall_s": time.time() - r.t0,
                 "plan_dir": str(Path(self.o.plan_dir).resolve())}
        stderr = (r.work / "stderr.log").read_text(errors="replace")
        if rc == 0 and (r.work / "manifest.json").exists():
            m = json.loads((r.work / "manifest.json").read_text())
            run_id = m["run_id"]
            if m.get("candidate_id") != meta.get("candidate_key"):
                entry["warning"] = f"candidate_id {m.get('candidate_id')} != planner candidate_key {meta.get('candidate_key')}"
            status = m.get("status", "ok")
            if status == "ok" and meta.get("mode") == "failure_free":
                s = json.loads((r.work / "summary.json").read_text())
                status = runtime_infeasible(s) or "ok"
            dest = self.o.runs_dir / run_id
            if dest.exists():
                shutil.rmtree(dest)
            r.work.rename(dest)
            entry.update(run_id=run_id, dir=run_id, status=status, reason="")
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
        if meta["mode"] == "failure_free":
            return False
        for e in index.values():
            em = e.get("meta") or {}
            ff_cands = [em.get("candidate_key")] + [s.get("candidate_key") for s in em.get("ff_siblings") or []]
            if (em.get("mode") == "failure_free" and meta["candidate_key"] in ff_cands
                    and em.get("cell") == meta.get("ff_cell") and str(e.get("status", "")).startswith("infeasible")):
                entry = {"planner_key": line["planner_key"], "meta": meta, "run_id": None, "dir": None,
                         "status": e["status"], "reason": "failure-free run infeasible"}
                append_index(self.o.runs_dir, entry)
                index[line["planner_key"]] = entry
                self.o.log(f"[{e['status']}] {meta['mode']} rep {meta['rep']} {line['planner_key']} (failure-free infeasible)")
                return True
        return False

    def run(self) -> dict:
        if not Path(self.o.bin).exists():
            raise FileNotFoundError(f"spotlab-run not found at {self.o.bin} (build: cargo build --profile sim -p spotlab --bin spotlab-run)")
        index = read_index(self.o.runs_dir)
        lines = load_plan(self.o.plan_dir)
        unsupported = [l for l in lines if l["status"] != "planned"]
        if unsupported:
            self.o.log(f"skipping {len(unsupported)} unsupported runs ({unsupported[0]['reason']})")

        def todo(mode_ff: bool):
            return [l for l in load_plan(self.o.plan_dir) if l["status"] == "planned"
                    and (l["mode"] == "failure_free") == mode_ff and not is_done(index.get(l["planner_key"]), self.o.retry_errors)]

        ff = todo(True)
        if ff:
            rep = self.check_budget(lines, index)
            if not rep["fits"] and rep["unmeasured_runs"] == 0 and not self.o.ignore_budget:
                self.o.log("warning: projected over budget before the pilot; continuing with failure-free runs")
            self._execute(ff, index)
        rest = todo(False)
        if rest:
            lines = self.reduce_if_needed(load_plan(self.o.plan_dir), index)
            self._execute(todo(False), index)
        final = load_plan(self.o.plan_dir)
        counts: Dict[str, int] = {}
        for l in final:
            e = index.get(l["planner_key"])
            st = (e or {}).get("status", l["status"] if l["status"] != "planned" else "pending")
            st = st.split("(")[0]
            counts[st] = counts.get(st, 0) + 1
        rep = self.check_budget(final, index)
        return {"counts": counts, "budget": rep}
