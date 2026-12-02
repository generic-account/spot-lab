"""TTFT-overhead sensitivity: SLO satisfaction with an additive TTFT overhead ``o`` (e.g. a
front-end / tokenizer / network hop the simulator does not model) applied **before** the SLO
check, i.e. a unit stays SLO-satisfying iff every one of its counted requests was satisfying and
``ttft + o ≤ TTFT_max(L, input_tokens) = a_s + b_s_per_input_token · input_tokens``.

Two methods, recorded per run in ``ttft_overhead_method``:

* ``per-request`` (exact): from ``requests.jsonl.zst`` (``[runs].artifacts.requests`` on). Units
  are the ``unit`` field (request in open loop, session in closed loop: a session fails if any
  of its turns fails). At o = 0 it must reproduce ``summary.slo.n_slo`` (checked; a mismatch is
  reported in ``ttft_overhead_check``).
* ``histogram (approximate)``: only merged TTFT histograms exist. N_SLO(o) = N_SLO −
  mass of TTFT in (T − o, T], with T = ``a_s`` (the per-token term is ignored, so the loss is
  estimated at the shortest bound), capped at N_SLO. Open loop only in spirit; labelled
  approximate everywhere it is shown.

Columns added to the ledger frame: ``n_slo__<L>@ttft+<o>s`` for every SLO name L and overhead o.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import pandas as pd

from . import hist as H

DEFAULT_OVERHEADS = (0.0, 0.3)
EXACT = "per-request"
APPROX = "histogram (approximate)"


def col(slo: str, o: float) -> str:
    return f"n_slo__{slo}@ttft+{o:g}s"


def slo_bounds(run_dir: Path) -> Dict[str, Tuple[float, float]]:
    """{L: (a_s, b_s_per_input_token)} from run.toml ``[[slo]]``."""
    try:
        import tomllib

        cfg = tomllib.loads((Path(run_dir) / "run.toml").read_text())
    except (OSError, ValueError):
        return {}
    out = {}
    for s in cfg.get("slo") or []:
        t = s.get("ttft") or {}
        if isinstance(t, (int, float)):
            out[s["name"]] = (float(t), 0.0)
        else:
            out[s["name"]] = (float(t.get("a_s", s.get("ttft_max_s", math.inf))), float(t.get("b_s_per_input_token", 0.0)))
    return out


def _requests(run_dir: Path):
    p = Path(run_dir) / "requests.jsonl.zst"
    if p.exists():
        import zstandard

        with open(p, "rb") as f:
            for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8"):
                if line.strip():
                    yield json.loads(line)
        return
    p = Path(run_dir) / "requests.jsonl"
    if p.exists():
        with open(p) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def has_requests(run_dir: Path) -> bool:
    return any((Path(run_dir) / n).exists() for n in ("requests.jsonl.zst", "requests.jsonl"))


def per_request(run_dir: Path, overheads: Sequence[float], bounds: Mapping[str, Tuple[float, float]]) -> Dict[str, Dict[float, int]]:
    """{L: {o: N_SLO(o)}} from per-request records (exact)."""
    ok: Dict[str, Dict[float, Dict[str, bool]]] = {L: {o: {} for o in overheads} for L in bounds}
    for r in _requests(run_dir):
        if not r.get("counted"):
            continue
        u = str(r.get("unit", r.get("id")))
        sok = r.get("slo_ok_by_L") or {}
        ttft = r.get("ttft_s")
        n_in = float(r.get("input_tokens") or 0)
        for L, (a, b) in bounds.items():
            base = bool(sok.get(L, False))
            for o in overheads:
                good = base and (o == 0 or (ttft is not None and ttft + o <= a + b * n_in))
                d = ok[L][o]
                d[u] = d.get(u, True) and good
    return {L: {o: sum(1 for v in d.values() if v) for o, d in m.items()} for L, m in ok.items()}


def _mass_between(h: Mapping, lo: float, hi: float) -> float:
    """Histogram mass in (lo, hi] with geometric interpolation inside buckets."""
    n = H._norm(h)
    if hi <= lo:
        return 0.0
    tot = 0.0
    for i, c in enumerate(n["counts"]):
        if c <= 0:
            continue
        a, b = H.lower_edge(i), H.upper_edge(i)
        x0, x1 = max(a, lo), min(b, hi)
        if x1 <= x0:
            continue
        frac = math.log(x1 / x0) / math.log(b / a) if x0 > 0 else (1.0 if x1 >= b else 0.0)
        tot += c * frac
    return tot


def from_histogram(row: Mapping, overheads: Sequence[float], bounds: Mapping[str, Tuple[float, float]]) -> Dict[str, Dict[float, float]]:
    """{L: {o: N_SLO(o)}} approximated from the merged TTFT histogram (see module doc)."""
    h = json.loads(row["hist_ttft"]) if isinstance(row.get("hist_ttft"), str) else {}
    out = {}
    for L, (a, _b) in bounds.items():
        n = float(row.get(f"n_slo__{L}", 0) or 0)
        out[L] = {o: (n if o == 0 else max(0.0, n - min(n, _mass_between(h, max(a - o, 0.0), a)))) for o in overheads}
    return out


def add_columns(df: pd.DataFrame, overheads: Iterable[float] = DEFAULT_OVERHEADS, *, prefer_requests: bool = True) -> pd.DataFrame:
    """Adds ``n_slo__<L>@ttft+<o>s`` columns, ``ttft_overhead_method`` and ``ttft_overhead_check``."""
    overheads = sorted({0.0, *map(float, overheads)})
    df = df.copy()
    slos = sorted(c[len("n_slo__"):] for c in df.columns if c.startswith("n_slo__") and "@" not in c)
    for L in slos:
        for o in overheads:
            df[col(L, o)] = math.nan
    df["ttft_overhead_method"] = None
    df["ttft_overhead_check"] = None
    if "run_dir" not in df.columns:
        return df
    for i, r in df.iterrows():
        if str(r.get("status")) != "ok" or not isinstance(r.get("run_dir"), str):
            continue
        bounds = {L: v for L, v in slo_bounds(Path(r["run_dir"])).items() if L in slos}
        if not bounds:
            continue
        if prefer_requests and has_requests(Path(r["run_dir"])):
            res = per_request(Path(r["run_dir"]), overheads, bounds)
            method = EXACT
            bad = [L for L in bounds if res[L][0.0] != int(r.get(f"n_slo__{L}", -1))]
            df.at[i, "ttft_overhead_check"] = "ok" if not bad else f"o=0 mismatch vs summary for {bad}"
        else:
            res = from_histogram(r, overheads, bounds)
            method = APPROX
        for L, m in res.items():
            for o, n in m.items():
                df.at[i, col(L, o)] = n
        df.at[i, "ttft_overhead_method"] = method
    return df


def method_label(methods: Iterable[Optional[str]]) -> str:
    m = {x for x in methods if isinstance(x, str)}
    if not m:
        return "unavailable"
    if m == {EXACT}:
        return EXACT
    if m == {APPROX}:
        return APPROX
    return "mixed (per-request where available, else histogram; approximate)"
