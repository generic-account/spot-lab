"""Outputs v1 contract (docs/schemas.md §6.7): the frozen schema module, the fixture run dirs
that WP P / WP A build against, and the generated tables in schemas.md."""
import json
import re
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from analysis.tests.fixtures.outputs_v1 import make_fixture as MF
from tools.common import outputs_schema as S

REPO = Path(__file__).resolve().parents[2]
RUNS = MF.RUNS
A, B, C = (RUNS / r for r in ("a0000000000000a1", "b0000000000000b2", "c0000000000000c3"))


@pytest.mark.parametrize("run", [A, B], ids=["A-standard", "B-full"])
def test_fixture_runs_validate(run):
    assert S.validate_run_dir(run) == []


def test_fixture_covers_every_table_and_scenario():
    seen = set()
    for run in (A, B):
        o = json.loads((run / "outputs.json").read_text())
        seen |= set(S.tables_for(o["level"], o["workload_form"]))
    assert seen == set(S.TABLES)
    req = S.read_table(A / "requests.parquet").to_pydict()
    assert {"completed", "timed_out", "censored"} <= set(req["status"])
    assert {"in_place", "recomputed_at_kill"} <= set(req["recovery_path"])
    assert any(len(c) == 2 for c in req["cached_tokens"])
    rep = S.read_table(A / "ts_replica.parquet").to_pydict()
    assert {"serving", "noticed", "ended", "starting"} <= set(rep["state"])
    reqb = S.read_table(B / "requests.parquet").to_pydict()
    assert all(w is not None for w in reqb["prefill_worker"])


def test_index_and_legacy_run():
    idx = [json.loads(l) for l in (RUNS / "index.jsonl").read_text().splitlines()]
    assert {e["run_id"]: e["outputs_level"] for e in idx} == {
        "a0000000000000a1": "standard", "b0000000000000b2": "full", "c0000000000000c3": "legacy"}
    assert "legacy" in S.validate_run_dir(C)[0]
    assert not (C / "outputs.json").exists() and (C / "requests.jsonl.zst").exists()
    summary_c = json.loads((C / "summary.json").read_text())
    assert not set(S.SUMMARY_V1_KEYS) & set(summary_c)
    # Core-set comparison of A (v1) and C (legacy, same scenario): the filter makes
    # instance_events equal, and summaries agree outside the v1 keys.
    insts = S.read_jsonl(C / "instances.jsonl")
    old = S.read_jsonl(C / "instance_events.jsonl")
    assert S.filter_instance_events(old, insts) == S.read_jsonl(A / "instance_events.jsonl")
    assert len(old) > len(S.read_jsonl(A / "instance_events.jsonl"))
    summary_a = json.loads((A / "summary.json").read_text())
    assert {k: v for k, v in summary_a.items() if k not in S.SUMMARY_V1_KEYS} == summary_c


def test_fixture_is_reproducible(tmp_path):
    MF.write_all(tmp_path / "runs")
    for f in sorted(p for p in RUNS.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        g = tmp_path / "runs" / f.relative_to(RUNS)
        assert g.is_file(), f
        if f.suffix == ".parquet":
            assert pq.read_table(f).equals(pq.read_table(g)), f
        elif f.suffix == ".zst" or f.name == "outputs.json":
            continue  # bytes depend on the zstd / pyarrow versions; contents checked elsewhere
        else:
            assert f.read_text() == g.read_text(), f


def test_minimal_level_variant(tmp_path):
    d = MF.write_run(tmp_path, "A", "minimal")
    assert S.validate_run_dir(d) == []
    assert not (d / "requests.parquet").exists() and not (d / "ts_replica.parquet").exists()
    for f in ("summary.json", "instances.jsonl", "instance_events.jsonl", "manifest.json"):
        assert (d / f).read_text() == (A / f).read_text(), f  # level-independent core files


def test_schemas_md_tables_in_sync():
    text = (REPO / "docs" / "schemas.md").read_text()
    m = re.search(r"<!-- BEGIN generated: python -m tools.common.outputs_schema --markdown -->\n(.*?)<!-- END generated -->",
                  text, re.S)
    assert m, "generated block missing from docs/schemas.md §6.7.2"
    assert m.group(1) == S.markdown(), "regenerate with: python -m tools.common.outputs_schema --markdown"


# ------------------------------------------------------------------------------ the validator bites
def _copy(tmp_path, run=A):
    d = tmp_path / run.name
    shutil.copytree(run, d)
    return d


def _rewrite(d, table, fn):
    fname = S.TABLES[table][0]
    t = fn(pq.read_table(d / fname))
    pq.write_table(t, d / fname, compression="zstd")
    o = json.loads((d / "outputs.json").read_text())
    o["files"][fname].update(rows=t.num_rows, bytes=(d / fname).stat().st_size)
    (d / "outputs.json").write_text(json.dumps(o))


def test_validator_rejects_type_nullability_enum_and_order(tmp_path):
    d = _copy(tmp_path)
    _rewrite(d, "requests", lambda t: t.set_column(t.schema.get_field_index("attempts"), "attempts",
                                                   t.column("attempts").cast(pa.uint32())))
    assert any("attempts: type" in e for e in S.validate_run_dir(d))

    d = _copy(tmp_path / "x")
    def bad_enum(t):
        i = t.schema.get_field_index("state")
        vals = t.column("state").to_pylist()
        vals[0] = "zombie"
        return t.set_column(i, t.schema.field(i), pa.array(vals, pa.string()))
    _rewrite(d, "ts_replica", bad_enum)
    assert any("zombie" in e for e in S.validate_run_dir(d))

    d = _copy(tmp_path / "y")
    _rewrite(d, "requests", lambda t: t.take(list(range(t.num_rows))[::-1]))
    assert any("rows not strictly" in e for e in S.validate_run_dir(d))

    d = _copy(tmp_path / "z")
    def drop_nullable(t):
        f = t.schema.field("req_id")
        return t.set_column(t.schema.get_field_index("req_id"), pa.field("req_id", f.type, nullable=True),
                            t.column("req_id"))
    _rewrite(d, "requests", drop_nullable)
    assert any("req_id: nullable" in e for e in S.validate_run_dir(d))


def test_validator_checks_invariants(tmp_path):
    d = _copy(tmp_path)
    s = json.loads((d / "summary.json").read_text())
    s["bill"]["total"] += 1.0
    (d / "summary.json").write_text(json.dumps(s))
    assert any("bill.total" in e for e in S.validate_run_dir(d))

    d = _copy(tmp_path / "x")
    ev = S.read_jsonl(d / "instance_events.jsonl") + [
        {"t_s": 1.0, "kind": "pool_event", "instance": None, "event_id": 99, "details": {"pool": MF.UNUSED}}]
    (d / "instance_events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev))
    assert any("not filtered" in e for e in S.validate_run_dir(d))

    o = json.loads((A / "outputs.json").read_text())
    o["dt_s"]["fleet"] = 5.0
    assert any("dt_s" in e for e in S.validate_outputs_json(o))


def test_helpers():
    assert [S.slo_category(m) for m in (0, 1, 2, 4, 3, 5, 6, 7, 8)] == list(S.SLO_FAIL_CATEGORIES)
    assert S.input_bucket(0) == "0-1024" and S.input_bucket(1024) == "1024-4096"
    assert S.input_bucket(300_000) == "262144-inf"
    assert S.occ_bucket(S.OCC_KV_EDGES, 1.0) == 9 and S.occ_bucket(S.OCC_COUNT_EDGES, 5000) == 11
    assert S.tables_for("minimal", "session") == ["actions", "ts_fleet", "ts_role"]
    assert "sessions" in S.tables_for("standard", "session") and "sessions" not in S.tables_for("full", "request")
    sch = S.arrow_schema("requests", ["a", "b"])
    assert sch.names[-2:] == ["slo_fail_a", "slo_fail_b"]
