"""tools/validation/bench/bench.py `stale_reason`: why a prepared run dir no longer reflects
its point. Read-only: checking never writes the spec cache."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("bench_under_test", ROOT / "tools/validation/bench/bench.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

POINT = {"id": "x", "model": "llama3.1-8b", "gpu": "h100_sxm", "tp": 1, "tuple": "label",
         "load": {"type": "closed", "concurrency": 4, "n": 8}}


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "SPECS", tmp_path / "spec")
    d = tmp_path / "runs/x"
    d.mkdir(parents=True)
    return d


def _prepare(run, p=POINT, kv_blocks=100):
    (run / "scenario.json").write_text(json.dumps({**p, "tuple": {"kv_blocks": kv_blocks}}))


def test_not_prepared_and_point_changed(run):
    assert B.stale_reason(run, POINT) == "not_prepared"
    _prepare(run)
    assert B.stale_reason(run, POINT) == "not_prepared"  # scenario.json but no run.toml yet
    assert B.stale_reason(run, dict(POINT, tp=2)) == "point_changed"


def test_kv_sizing_changed_and_outputs_older_than_config(run):
    _prepare(run)
    (run / "run.toml").write_text("")
    assert B.stale_reason(run, POINT) is None  # never compiled here: nothing to compare
    B.SPECS.mkdir()
    (B.SPECS / f"{B.tuple_key(POINT)}.kv.json").write_text(json.dumps({"kv_blocks": 100, "kv_tokens": 6400}))
    assert B.stale_reason(run, POINT) is None
    _prepare(run, kv_blocks=99)
    assert B.stale_reason(run, POINT) == "kv_sizing_changed"
    _prepare(run)
    out = run / "aisim/requests.jsonl"
    out.parent.mkdir()
    out.write_text("")
    t = (run / "run.toml").stat().st_mtime
    os.utime(out, (t - 10, t - 10))
    assert B.stale_reason(run, POINT) == "outputs_older_than_config"


def test_check_writes_no_spec_cache(run):
    p = dict(POINT, model="dsv4-flash-fp8", tp=8)
    blocks = B.DSV4_FIXED[("h100_sxm", 8)][1]
    _prepare(run, p, kv_blocks=blocks)
    (run / "run.toml").write_text("")
    assert B.stale_reason(run, p) is None
    assert not B.SPECS.exists()
    _prepare(run, p, kv_blocks=blocks + 1)
    assert B.stale_reason(run, p) == "kv_sizing_changed"
    assert not B.SPECS.exists()
