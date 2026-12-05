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
    assert seen == set(S.tables_for("full", "session"))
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


def test_outputs_json_anomalies_optional():
    o = json.loads((A / "outputs.json").read_text())
    assert S.validate_outputs_json(o) == []
    o["anomalies"] = {"unknown_replica": 3}
    assert S.validate_outputs_json(o) == []
    for bad in ({}, {"unknown_replica": 0}, {"other": 1}, [1]):
        o["anomalies"] = bad
        assert any("anomalies" in e for e in S.validate_outputs_json(o)), bad
    o.pop("anomalies")
    o["extra"] = 1
    assert any("keys" in e for e in S.validate_outputs_json(o))


def test_helpers():
    assert [S.slo_category(m) for m in (0, 1, 2, 4, 3, 5, 6, 7, 8)] == list(S.SLO_FAIL_CATEGORIES)
    assert S.input_bucket(0) == "0-1024" and S.input_bucket(1024) == "1024-4096"
    assert S.input_bucket(300_000) == "262144-inf"
    assert S.occ_bucket(S.OCC_KV_EDGES, 1.0) == 9 and S.occ_bucket(S.OCC_COUNT_EDGES, 5000) == 11
    assert S.tables_for("minimal", "session") == ["actions", "ts_fleet", "ts_role"]
    assert "sessions" in S.tables_for("standard", "session") and "sessions" not in S.tables_for("full", "request")
    sch = S.arrow_schema("requests", ["a", "b"])
    assert sch.names[-2:] == ["slo_fail_a", "slo_fail_b"]
    assert [S.session_slo_category(m) for m in range(8)] == [
        "met", "turn_failed", "unreleased", "turn_failed+unreleased", "late", "turn_failed+late",
        "unreleased+late", "all3"]
    assert S.grid(10.0, (25.0, 95.0), 30.0) == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0), (25.0, 30.0)]
    assert S.grid(10.0, (0.0, 0.0), 0.0) == []


# ------------------------------------------------------------------------------ G0 regression cases
@pytest.mark.parametrize("level", ["minimal", "standard", "full"])
def test_total_outage_and_killed_before_ready(tmp_path, level):
    d = MF.write_run(tmp_path, "O", level)
    assert S.validate_run_dir(d) == []
    insts = {i["id"]: i for i in S.read_jsonl(d / "instances.jsonl")}
    assert insts[1]["ready_s"] is None and insts[1]["end_kind"] == "provider_kill"
    assert insts[1]["bill"]["refunded"] == pytest.approx(insts[1]["bill"]["startup"])  # incl. 60 s top-up
    f = S.read_table(d / "ts_fleet.parquet").to_pydict()
    assert max(f["buffered"]) == 1  # request released at 35 s waits for instance 2
    if level == "minimal":
        return
    rep = S.read_table(d / "ts_replica.parquet").to_pydict()
    assert 50.0 not in set(rep["t_lo"]) and 60.0 in set(rep["t_lo"])  # gap = total outage, allowed
    assert [st for w, st in zip(rep["worker"], rep["state"]) if w == 1] == ["starting", "ended"]


def test_filter_v2_keeps_launch_unavailable_pools(tmp_path):
    d = MF.write_run(tmp_path, "O", "standard")
    pools = [r["details"]["pool"] for r in S.read_jsonl(d / "instance_events.jsonl") if r["kind"] == "pool_event"]
    assert MF.UNUSED in pools  # named by a launch_unavailable row
    assert "g6e.12xlarge|us-east-1c|spot" not in pools


def test_zero_length_window(tmp_path):
    d = MF.write_run(tmp_path, "A", "standard", window=(40.0, 40.0))
    assert S.validate_run_dir(d) == []
    s = json.loads((d / "summary.json").read_text())
    assert s["bill"]["total"] == 0.0 and s["turns_counted"] == 0
    assert not any(S.read_table(d / "ts_fleet.parquet").to_pydict()["in_window"])


def test_no_requests(tmp_path):
    d = MF.write_run(tmp_path, "A", "full", drop_requests=True)
    assert S.validate_run_dir(d) == []
    assert pq.read_metadata(d / "requests.parquet").num_rows == 0


def test_cost_settlement_lands_in_kill_interval():
    s = json.loads((A / "summary.json").read_text())
    assert s["bill"]["refunded"] > 0
    r = S.read_table(A / "ts_role.parquet").to_pydict()
    refunds = {(lo, hi): v for lo, hi, v in zip(r["t_lo"], r["t_hi"], r["cost_refunded_usd"]) if v}
    assert list(refunds) == [(60.0, 70.0)]  # instance 0 killed at 60 s (refund incl. the 60 s top-up)
    assert refunds[(60.0, 70.0)] == pytest.approx(s["bill"]["refunded"])
    assert json.loads((A / "outputs.json").read_text())["cost_attribution"] == "final_bill_split.v1"


def test_session_checks(tmp_path):
    s = json.loads((B / "summary.json").read_text())
    assert sum(v for k, v in s["session_slo_fail"]["interactive"].items() if "unreleased" in k) == 1
    d = _copy(tmp_path, B)
    # NC1: an abandoned session's unreleased turn counts in turns_counted, not in slo_fail/hist_by
    n_rel = sum(g["n_counted"] for g in s["hist_by"]["input_tokens"]["groups"].values())
    assert n_rel == sum(s["slo_fail"]["interactive"].values()) == s["turns_counted"] - 1
    s2 = dict(s, turns_counted=n_rel - 1)
    assert any("turns_counted" in e for e in S.validate_summary_additions(s2, list(MF.SLOS), "session", ["prefill", "decode"]))
    s["session_slo_fail"]["interactive"]["met"] += 1
    (d / "summary.json").write_text(json.dumps(s))
    assert any("session_slo_fail" in e for e in S.validate_run_dir(d))


def test_pp_v2_reader_validator_and_backfill_with_v1(tmp_path):
    from analysis import ledger, outputs
    from tools.planner import outputs as merge

    def make_pp(parent, level):
        d = MF.write_run(parent, "A", level)
        manifest = d / "outputs.json"
        o = json.loads(manifest.read_text())
        assert S.validate_run_dir(d) == []
        assert S.TABLES["pp_replica_events"][0] not in o["files"]
        summary_path = d / "summary.json"
        summary = json.loads(summary_path.read_text())
        lo, hi = summary["window"]
        place = dict(t_s=lo, seq=0, role="aggregated", replica_id=0, generation=0, layout_id=12,
                     transition="attached", state="reconfiguring", p=1, worker=0, member_ids=[0],
                     causal_instance_ids=[], causal_event_ids=[], failure_json=None)
        joined = dict(place, seq=1, transition="joined", state="serving")
        failure = {"role": "aggregated", "failed_execution": {"replica": 0, "generation": 0},
                   "expected_repair": {"replica": 0, "generation": 1}, "failed": ["0/test"],
                   "cause": {"physical_loss": {"head_lost": False, "victims": [
                       {"instance": 0, "event": None, "kind": "user_terminate"}]}},
                   "occurred_at": hi - 1, "detect_at": hi - 1}
        lost = dict(place, seq=2, t_s=hi - 1, transition="invalidated", state="orphaned",
                    causal_instance_ids=[0], causal_event_ids=[None], failure_json=json.dumps(failure))
        rows = [place, joined, lost]
        table = pa.Table.from_pylist(rows, schema=S.arrow_schema("pp_replica_events", []))
        name, schema = S.TABLES["pp_replica_events"]
        pq.write_table(table, d / name)
        o["schema"] = S.PP_OUTPUTS_SCHEMA
        o["files"][name] = dict(schema=schema, rows=table.num_rows, bytes=(d / name).stat().st_size)
        manifest.write_text(json.dumps(o))
        summary["pp"] = {"aggregated": {
            "orphaned_replica_s": 1, "reconfiguring_replica_s": 0,
            "serving_replica_s_by_p": {"1": hi - lo - 1},
            "reload": "remote_all", "detect_s": 0, "restart_s": 60, "local_reload_bytes_per_s": None,
        }}
        summary_path.write_text(json.dumps(summary))
        return d

    root = tmp_path / "runs"
    d = make_pp(root, "standard")
    v1 = MF.write_run(root, "B", "full")
    assert S.validate_run_dir(d) == S.validate_run_dir(v1) == []
    events = outputs.load_pp_replica_events(root)
    assert list(events["seq"]) == [0, 1, 2]
    assert set(events["run_id"]) == {d.name}
    assert list(events.iloc[2]["causal_instance_ids"]) == [0]
    assert ledger.summary_columns(json.loads((d / "summary.json").read_text()))["pp_aggregated_orphaned_replica_s"] == 1
    full = make_pp(tmp_path / "backfill", "full")
    assert merge.compare_run_dirs(d, full) == []
    merge.install_backfill(d, full)
    assert merge.run_level(d) == "full"
    assert S.validate_run_dir(d) == []
    _rewrite(d, "pp_replica_events", lambda t: t.slice(1))
    assert any("seq must be contiguous" in e for e in S.validate_run_dir(d))


def test_pp_rebill_uses_physical_members_and_rounds_whole_groups():
    from analysis.ff_rebill import _rebill_ineligibility, price_sums_by_role

    rc = dict(instance_type="test", tp=1, pp=2, replicas=3, spot_fraction=0.5, standby=1)
    table = dict(aggregated=dict(rc, multi_instance="pp"))
    provider = {"schema": "provider.v2", "billing": {"rules": "aws_linux_v1", "granularity_s": 1,
                "refund": {"kind": "none"}}, "instance_type": [{"name": "test", "gpus": 1}]}
    assert _rebill_ineligibility({"candidate": table}, provider) is None
    assert price_sums_by_role(table, {"test": 2.0}, 0.5, {"aggregated": 1}) == {
        "aggregated": (8.0, 1.0, 6, 1)
    }
    table["aggregated"]["market_mix"] = [{"slot": "active", "market": "spot", "count": 3},
                                          {"slot": "active", "market": "on_demand", "count": 3}]
    assert "whole PP groups" in _rebill_ineligibility({"candidate": table}, provider)
    with pytest.raises(ValueError, match="whole groups"):
        price_sums_by_role(table, {"test": 2.0}, 0.5, {"aggregated": 1})


def test_pp_rebill_accepts_mixed_standby_markets():
    from analysis.ff_rebill import _rebill_ineligibility, price_sums_by_role

    mix = [
        {"slot": "active", "market": "spot", "count": 4},
        {"slot": "active", "market": "on_demand", "count": 2},
        {"slot": "standby", "market": "spot", "count": 1},
        {"slot": "standby", "market": "on_demand", "count": 1},
    ]
    table = {"aggregated": dict(instance_type="test", tp=1, pp=2, replicas=3,
                                multi_instance="pp", market_mix=mix)}
    provider = {"schema": "provider.v2", "billing": {"rules": "aws_linux_v1", "granularity_s": 1,
                "refund": {"kind": "none"}}, "instance_type": [{"name": "test", "gpus": 1}]}
    assert _rebill_ineligibility({"candidate": table}, provider) is None
    assert price_sums_by_role(table, {"test": 2.0}, 0.5, {"aggregated": 1}) == {
        "aggregated": (8.0, 3.0, 6, 2)
    }
    table["aggregated"].update(multi_instance="none", pp=1, replicas=6)
    assert "market_mix" in _rebill_ineligibility({"candidate": table}, provider)


@pytest.mark.parametrize("outputs", [None, "{invalid", "[]"], ids=["missing", "malformed", "non-object"])
def test_legacy_ledger_recovers_from_instances_with_invalid_outputs(tmp_path, outputs):
    from analysis.ledger import row_for_run

    instances = [
        dict(id=0, ready_s=0, noticed_s=1, ended_s=3, end_kind="provider_kill"),
        dict(id=1, ready_s=12, cause_instance=0),
    ]
    (tmp_path / "instances.jsonl").write_text("".join(json.dumps(i) + "\n" for i in instances))
    if outputs is not None:
        (tmp_path / "outputs.json").write_text(outputs)

    row = row_for_run(tmp_path)
    assert row["n_victims_recovered"] == 1
    cluster, = json.loads(row["recovery"])
    assert cluster["k_serving"] == 1
    assert cluster["victims"] == [
        {"id": 0, "kill_to_ready_s": 9, "notice_to_ready_s": 11, "via": "replacement"}
    ]


def test_pp_ledger_counts_execution_loss_once_and_keeps_detached_vm_settlement(tmp_path):
    from analysis.ledger import row_for_run

    pool = "test|us-east-1a|spot"
    instances = [
        dict(id=0, ready_s=0, noticed_s=3, ended_s=3, end_kind="provider_kill", bill={"refunded": 0.01}),
        dict(id=1, ready_s=0, noticed_s=1, ended_s=20, end_kind="provider_kill", bill={"refunded": 0.02}),
        dict(id=2, ready_s=12, cause_instance=1),
        dict(id=3, ready_s=12, cause_instance=0),
    ]
    (tmp_path / "instances.jsonl").write_text("".join(
        json.dumps(dict(i, pool=pool, role="aggregated")) + "\n" for i in instances
    ))
    (tmp_path / "summary.json").write_text(json.dumps({
        "bill": {"refunded": sum(i["bill"]["refunded"] for i in instances[:2])},
        "per_pool": {pool: {"provider_losses": 2}},
    }))
    joined = dict(t_s=0, seq=0, role="aggregated", replica_id=0, generation=0, layout_id=12,
                  transition="joined", state="serving", p=2, worker=0, member_ids=[0, 1],
                  causal_instance_ids=[], causal_event_ids=[], failure_json=None)
    invalidated = dict(joined, t_s=3, seq=1, transition="invalidated", state="orphaned",
                       causal_instance_ids=[0], causal_event_ids=[2])
    repaired = dict(joined, t_s=12, seq=2, generation=1, worker=1, member_ids=[3, 2])
    name, schema = S.TABLES["pp_replica_events"]
    table = pa.Table.from_pylist([joined, invalidated, repaired], schema=S.arrow_schema("pp_replica_events", []))
    pq.write_table(table, tmp_path / name)
    (tmp_path / "outputs.json").write_text(json.dumps({"schema": S.PP_OUTPUTS_SCHEMA, "files": {
        name: dict(schema=schema, rows=table.num_rows, bytes=(tmp_path / name).stat().st_size),
    }}))

    row = row_for_run(tmp_path)
    assert row["provider_losses"] == 2
    assert row["bill_refunded"] == pytest.approx(0.03)
    assert row["n_victims_recovered"] == 1
    first, second = json.loads(row["recovery"])
    assert (first["k"], first["k_serving"], first["kill_to_ready_s"]) == (1, 1, 9)
    assert (second["k"], second["k_serving"], second["victims"]) == (1, 0, [])
