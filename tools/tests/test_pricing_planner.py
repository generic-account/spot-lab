"""P3b clocks, covered starts, pricing controls and run.v3 producer acceptance."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tomllib

import pytest
import tomli_w

from tools.common.keyhash import keyed_uniform
from tools.planner import plan as P
from tools.planner.ids import rep_seed
from tools.planner.plan.pricing import (
    Clock, admissible_starts, calendar_rate, start_averaged_rate,
)

from tools.tests.test_planner import ROOT, _fail_spec, _opts, _plan_cfgs
from tools.tests.test_search_v3 import opts, spec

PRICES = ROOT / "tools/tests/fixtures/pricing/spot.jsonl"
ORIGIN = datetime(2026, 11, 1, 0, 30, tzinfo=timezone.utc)
HOUR = Clock("utc_hour", ORIGIN)


@pytest.fixture
def binary():
    path = Path(os.environ.get("SPOTLAB_RUN", ROOT / "bin/spotlab-run"))
    if not path.is_file():
        pytest.skip("spotlab-run has not been built")
    return path


def test_admissible_intersects_disjoint_interval_unions():
    clock = Clock("none", ORIGIN)
    a = [(90, 120, True), (10, 25, False), (0, 10, False)]
    assert admissible_starts(clock, {
        "a": ([(-1, 1)], a), "b": ([(-1, 1)], [(5, 20, False), (95, 110, True)]),
    }, 5) == [(10, 15), (95, 105)]


def test_opening_floor_and_predecessor():
    coverage = [(-1000, 10_000, True)]
    assert HOUR.floor(0) == -1800
    assert HOUR.ceil(-1000) == 1800
    assert admissible_starts(HOUR, {"p": ([(1800, 2)], coverage)}, 100) == [(1800, 9900)]
    with pytest.raises(P.PlanError, match="price_no_predecessor"):
        admissible_starts(HOUR, {"p": ([(12600, 2)], coverage)}, 100)


def test_horizon_touching_uncovered_gap():
    # If the only apparent start reaches an exclusive boundary exactly, it has
    # zero admissible mass. A later interval cannot repair that gap.
    with pytest.raises(P.PlanError, match="price_no_admissible_start"):
        admissible_starts(Clock("none", ORIGIN), {
            "p": ([(0, 1)], [(0, 10, False), (12, 19, True)]),
        }, 10)


@pytest.mark.parametrize("date,length", [("2026-03-08", 23), ("2026-11-01", 25)])
def test_pacific_midnight_follows_dst(date, length):
    origin = datetime.fromisoformat(date + "T12:00:00+00:00")
    clock = Clock("day_us_pacific", origin)
    assert clock.ceil(0) - clock.floor(0) == length * 3600
    assert clock.ceil(clock.floor(0)) == clock.floor(0)
    quarter = Clock("quarter_hour", ORIGIN)
    assert (quarter.floor(-1), quarter.ceil(-1)) == (-900, 0)


def test_constant_controls_integrate_billed_exposure():
    series = [(-1800, 2), (1800, 6)]
    coverage = [(-1800, 5400, False)]
    assert calendar_rate(HOUR, "p", series, coverage, (0, 5400), "duration_weighted_mean") == pytest.approx(14 / 3)
    assert calendar_rate(HOUR, "p", series, coverage, (0, 5400), "median") == 6
    # Crossing the step at 1800: exactly half of the uniform convolution is on each side.
    assert start_averaged_rate(series, [(0, 1200)], (600, 1800)) == pytest.approx(4)
    # Two disjoint start windows with unequal lengths.
    assert start_averaged_rate(series, [(0, 300), (2100, 3000)], (0, 300)) == pytest.approx(5)


def price_declaration(model="trace", **overrides):
    return dict(model=model, rows=str(PRICES), **overrides)


def set_pricing(path, pricing, *, event=False):
    doc = tomllib.loads(path.read_text())
    doc["environment"].pop("discount", None)
    doc["pricing"] = pricing
    doc["windows"].update(t_warm_s=10, t_end_s=120, max_tail_s=3600)
    doc.pop("robustness", None)
    doc["environment"]["h_per_instance_day"] = 10
    if event:
        doc["runs"]["modes"] = ["failure_free", "long_horizon", "event_conditioned"]
    path.write_bytes(tomli_w.dumps(doc).encode())
    return path


@pytest.mark.parametrize("code", [
    "price_pool_missing", "price_no_predecessor", "price_az_unmapped",
    "price_no_admissible_start", "price_window_uncovered",
])
def test_pricing_planning_errors(tmp_path, code):
    declaration = price_declaration()
    coverage = json.loads(Path(str(PRICES) + ".coverage.json").read_text())
    intervals = coverage["coverage"][0]["intervals"]
    zone = "us-east-1a"
    if code == "price_pool_missing":
        coverage["coverage"].pop(0)
    elif code == "price_no_predecessor":
        intervals[0].update(start_s=-12_600, end_s=-9000)
    elif code == "price_az_unmapped":
        zone = "us-east-1b"
    elif code == "price_no_admissible_start":
        intervals[0].update(end_s=100)
    else:
        intervals[0].update(start_s=-1000)
        declaration.update(model="pool_constant", start_utc="2026-11-01T00:30:00Z",
                           end_utc="2026-11-01T02:00:00Z")
    path = tmp_path / "override.coverage.json"
    path.write_text(json.dumps(coverage))
    declaration["coverage"] = str(path)
    experiment = set_pricing(_fail_spec(tmp_path), declaration)
    with pytest.raises(P.PlanError, match=code):
        P.plan(experiment, _opts(tmp_path / "plan", zone=zone))


@pytest.mark.parametrize("model", ["trace", "pool_constant"])
def test_price_evidence_provider_must_match_cell(tmp_path, binary, model):
    meta = json.loads(Path(str(PRICES) + ".meta.json").read_text())
    meta["provider"] = "other_cloud"
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta))
    declaration = price_declaration(model, meta=str(meta_path))
    if model == "pool_constant":
        declaration.update(start_utc="2026-11-01T00:30:00Z", end_utc="2026-11-01T02:00:00Z")
    experiment = set_pricing(_fail_spec(tmp_path), declaration)
    with pytest.raises(P.PlanError, match=r"^price_provider_mismatch: .*'other_cloud'.*'aws'"):
        P.plan(experiment, _opts(tmp_path / "plan", spotlab_bin=binary))


def test_adjacent_coverage_cannot_span_one_run(tmp_path):
    coverage = json.loads(Path(str(PRICES) + ".coverage.json").read_text())
    coverage["coverage"][0]["intervals"] = [
        dict(start_s=0, end_s=100, end_inclusive=False),
        dict(start_s=100, end_s=200, end_inclusive=True),
    ]
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps(coverage))
    meta = json.loads(Path(str(PRICES) + ".meta.json").read_text())
    meta["clock"] = "none"
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta))
    experiment = set_pricing(_fail_spec(tmp_path),
                             price_declaration(meta=str(meta_path), coverage=str(path)))
    doc = tomllib.loads(experiment.read_text())
    doc["windows"].update(t_end_s=150, max_tail_s=0)
    doc["runs"]["modes"] = ["failure_free"]
    experiment.write_text(tomli_w.dumps(doc))
    with pytest.raises(P.PlanError, match="price_no_admissible_start"):
        P.plan(experiment, _opts(tmp_path / "plan"))


@pytest.mark.parametrize("field,value", [
    ("usd_per_hour", "2"), ("usd_per_hour", True), ("t_s", "-5400"),
    ("zone", 4), ("pool_type", ""), ("extra", 1),
])
def test_invalid_price_row_rejected_in_planning(tmp_path, field, value):
    first, *rest = PRICES.read_text().splitlines()
    row = json.loads(first)
    row[field] = value
    rows = tmp_path / "invalid.jsonl"
    rows.write_text("\n".join([json.dumps(row), *rest]) + "\n")
    declaration = price_declaration(
        meta=str(PRICES) + ".meta.json", coverage=str(PRICES) + ".coverage.json",
    )
    declaration["rows"] = str(rows)
    experiment = set_pricing(_fail_spec(tmp_path), declaration)
    with pytest.raises(P.PlanError, match="invalid (spot observation|price pool)"):
        P.plan(experiment, _opts(tmp_path / "plan"))


def test_bounded_window_without_predecessor():
    with pytest.raises(P.PlanError, match="price_no_predecessor"):
        admissible_starts(Clock("none", ORIGIN), {
            "p": ([(70, 1)], [(0, 200, True)]),
        }, 20, (0, 50))


def test_distinct_trace_window_ids_survive_failure_free_dedup(tmp_path, binary):
    experiment = set_pricing(spec(tmp_path, roles="replicas", tp="tp = [4]", modes='["failure_free"]'),
                             [price_declaration(window_id=label) for label in ("a", "b")])
    out = tmp_path / "plan"
    P.plan(experiment, opts(out, spotlab_bin=binary))
    by_candidate_rep = {}
    for line, cfg in _plan_cfgs(out):
        pair = by_candidate_rep.setdefault((line["meta"]["candidate_key"], line["rep"]), [])
        pair.append((cfg["pricing"].get("window_id"), cfg["t0_utc"], line["planner_key"]))
    assert by_candidate_rep
    for pair in by_candidate_rep.values():
        assert {label for label, _, _ in pair} == {"a", "b"}
        assert len({key for _, _, key in pair}) == 2
        assert len({start for _, start, _ in pair}) == 1


def test_trace_start_shared_by_rep_and_all_arms(tmp_path, binary):
    experiment = set_pricing(_fail_spec(tmp_path), price_declaration(), event=True)
    out = tmp_path / "plan"
    options = _opts(out, spotlab_bin=binary)
    P.plan(experiment, options)
    entries = _plan_cfgs(out)
    first = (out / "plan.jsonl").read_bytes()
    P.plan(experiment, options)
    assert (out / "plan.jsonl").read_bytes() == first
    by_rep = {}
    for line, cfg in entries:
        by_rep.setdefault(line["rep"], set()).add(cfg["t0_utc"])
    assert len(by_rep) == 4 and all(len(stamps) == 1 for stamps in by_rep.values())
    assert len(set.union(*by_rep.values())) == 4
    assert {line["mode"] for line, _ in entries} == {"failure_free", "long_horizon", "event_conditioned"}
    assert {line["meta"]["pair"]["arm"] for line, _ in entries if "pair" in line["meta"]} == {"base", "event"}
    assert len({line["meta"]["candidate_key"] for line, _ in entries}) > 1
    assert all(cfg["schema"] == "run.v3" and "pricing" not in cfg["environment"] for _, cfg in entries)


def test_pricing_axis_emits_r1_identity_configs(tmp_path, binary):
    bounds = dict(start_utc=ORIGIN, end_utc=datetime(2026, 11, 1, 3, 30, tzinfo=timezone.utc))
    declarations = [
        "discount:0.7",
        price_declaration(**bounds),
        price_declaration("pool_constant", window_id="november", **bounds),
        price_declaration("pool_constant", exposure="start_averaged", window_id="november", **bounds),
    ]
    experiment = set_pricing(spec(tmp_path, roles="replicas", tp="tp = [4]", modes='["failure_free"]'),
                             declarations)
    out = tmp_path / "plan"
    P.plan(experiment, opts(out, spotlab_bin=binary))
    env_ids = {}
    candidates = {}
    starts = {}
    for line, cfg in _plan_cfgs(out):
        pricing = cfg["pricing"]
        kind = pricing.get("window_id", pricing["model"])
        candidates.setdefault(kind, set()).add((line["rep"], line["meta"]["candidate_key"]))
        if kind == "discount":
            assert cfg["environment"]["discount"] == 0.7
        else:
            assert {"rows", "meta", "coverage"} <= pricing.keys()
        starts.setdefault(line["rep"], set()).add(cfg["t0_utc"])
        expected_offset = keyed_uniform(rep_seed(20261201, cfg["rep"]), ["price_t0"]) * (10800 - 3720)
        timestamp = datetime.fromisoformat(cfg["t0_utc"])
        assert (timestamp - ORIGIN).total_seconds() == pytest.approx(expected_offset, abs=1e-6)
        if kind == "november":
            assert pricing["spot_usd_per_hour"]["p5.48xlarge|use1-az4"] == pytest.approx(16 / 3)
        if kind not in env_ids or cfg["rep"] == 1:
            result = subprocess.run([binary, "identity", out / line["toml"]], cwd=ROOT,
                                    capture_output=True, text=True, check=True)
            identity = json.loads(result.stdout)
            assert identity["run_id"] == line["planner_key"]
            assert identity["candidate_id"] == line["meta"]["candidate_key"]
            env_ids.setdefault(kind, set()).add(identity["env_id"])
    assert set(env_ids) == {"discount", "trace", "november", "start_averaged:november"}
    assert all(keys == candidates["trace"] for keys in candidates.values())
    assert all(len(stamps) == 1 for stamps in starts.values())
    assert all(len(ids) == 1 for ids in env_ids.values())
    assert len(set.union(*env_ids.values())) == 4


def test_market_mix_matches_rounded_fraction_identity(tmp_path, binary):
    f = set_pricing(spec(tmp_path, roles="replicas", tp="tp = [4]", replicas=6, modes='["failure_free"]'),
                    price_declaration())
    doc = tomllib.loads(f.read_text())
    doc["runs"]["modes"].append("event_conditioned")
    doc["runs"]["event_conditioned"] = {"k": [1], "t0_per_k": 2, "h_rec_s": 120}
    role = doc["search"]["aggregated"]
    role.update(spot_fraction=[0.5], standby=[0])
    f.write_bytes(tomli_w.dumps(doc).encode())
    a, b = (tmp_path / label for label in ("a", "b"))
    P.plan(f, opts(a, spotlab_bin=binary))
    role.pop("spot_fraction")
    role.pop("standby")
    role["market_mix"] = [
        {"slot": "active", "market": "spot", "count": 2},
        {"slot": "active", "market": "on_demand", "count": 1},
        {"slot": "standby", "market": "on_demand", "count": 0},
    ]
    f.write_bytes(tomli_w.dumps(doc).encode())
    P.plan(f, opts(b, spotlab_bin=binary))
    assert {l["planner_key"] for l, _ in _plan_cfgs(a)} == {l["planner_key"] for l, _ in _plan_cfgs(b)}
    assert {l["meta"]["candidate_key"] for l, _ in _plan_cfgs(a)} == {
        l["meta"]["candidate_key"] for l, _ in _plan_cfgs(b)}
