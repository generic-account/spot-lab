"""End to end (availability.md §5, WP R3): `spotlab-run` on an availability config with every
`[outputs]` flag and the refusal probe, then `validate_run_dir` (which includes
`validate_availability_blocks`) on the run directory."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib

import pytest
import tomli_w

from tools.paths import main_checkout
from tools.tests.test_planner import ROOT
from tools.common import outputs_schema as S

FIXTURES = ROOT / "tools/tests/fixtures"
PARAMS = ROOT / "spotlab/tests/fixtures/availability/params_v3.json"


def _bin():
    for root in (ROOT, main_checkout(ROOT)):
        b = root / "bin/spotlab-run"
        if b.exists():
            return b
    return None


@pytest.mark.skipif(_bin() is None, reason="spotlab-run not built (tools/cargo_shared.sh build ...)")
@pytest.mark.parametrize("probe_s", [180.0, "oracle"])
def test_availability_run_dir_validates(tmp_path, probe_s):
    cfg = tomllib.loads((FIXTURES / "avail_run_v4.toml").read_text().replace("<REPO>", str(ROOT)))
    un = cfg["environment"]["unavailable"]
    un["params"] = str(PARAMS)
    un["params_sha256"] = hashlib.sha256(PARAMS.read_bytes()).hexdigest()
    un["probe_s"] = probe_s
    cfg["outputs"]["subwindow_s"] = 10000.0  # 43,200 / 10,000: a partial last sub-window
    (tmp_path / "run.toml").write_text(tomli_w.dumps(cfg))
    out = tmp_path / "out"
    subprocess.run([str(_bin()), str(tmp_path / "run.toml"), str(out)], check=True, capture_output=True)

    assert S.validate_run_dir(out) == []
    s = json.loads((out / "summary.json").read_text())
    for k in ("availability", "fleet_mix", "event_stream", "subwindows"):
        assert k in s, k
    assert len(s["subwindows"]["items"]) == 5
    assert len(s["fleet_mix"]["aggregated"]["subwindows"]) == 5
    assert "-0.0" not in json.dumps(s["fleet_mix"])  # an empty f64 sum is -0.0 in Rust
    assert set(s["availability"]["per_pool"]) >= set(cfg["pool_universe"])
    insts = S.read_jsonl(out / "instances.jsonl")
    assert insts and all(i["purpose"] in S.PURPOSES for i in insts)
    evs = S.read_jsonl(out / "instance_events.jsonl")
    assert all("window" in e["details"] for e in evs if e["kind"] == "pool_event")
    for e in evs:
        if e["kind"] == "launch_unavailable":
            d = e["details"]
            if probe_s == "oracle":
                assert d["retry_at_s"] == d["until_s"]
            else:
                assert d["retry_at_s"] == pytest.approx(e["t_s"] + probe_s)


@pytest.mark.parametrize(("mutation", "error"), [
    ("reopen", "prespin_started while replacement 2 is still owned"),
    ("terminal_before_close", "fallback_interrupted while replacement 2 is still owned"),
    ("close_without_open", "committed has no open ownership"),
    ("close_wrong_spot", "committed must name replacement 2"),
])
def test_opf_ownership_mutations_are_rejected(mutation, error):
    creation = {"note": "rebalance", "od": 1, "spot": None, "transition": "fallback_created", "reason": "refused"}
    opening = dict(creation, spot=2, transition="prespin_started", reason="none")
    closing = dict(opening, transition="committed")
    notes = [creation, opening, closing]
    assert S.check_note_invariants(notes) == []
    assert S.check_note_invariants(notes[:-1]) == []
    if mutation == "reopen":
        notes.insert(2, dict(opening, spot=3))
    elif mutation == "terminal_before_close":
        notes[-1] = dict(creation, transition="fallback_interrupted", reason="notice")
    elif mutation == "close_without_open":
        del notes[1]
    else:
        notes[-1] = dict(closing, spot=3)
    assert any(error in e for e in S.check_note_invariants(notes))
