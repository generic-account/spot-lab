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
    added = set(S.SUMMARY_V1_KEYS) | set(S.SUMMARY_REPLICA_KEYS)
    assert not added & set(summary_c)
    # Core-set comparison of A (v1) and C (legacy, same scenario): the filter makes
    # instance_events equal, and summaries agree outside the v1 keys.
    insts = S.read_jsonl(C / "instances.jsonl")
    old = S.read_jsonl(C / "instance_events.jsonl")
    assert S.filter_instance_events(old, insts) == S.read_jsonl(A / "instance_events.jsonl")
    assert len(old) > len(S.read_jsonl(A / "instance_events.jsonl"))
    summary_a = json.loads((A / "summary.json").read_text())
    assert {k: v for k, v in summary_a.items() if k not in added} == summary_c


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
    fname = S.table_file(table, json.loads((d / "outputs.json").read_text())["schema"])[0]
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
    assert S.tables_for("minimal", "session") == ["actions", "ts_fleet", "ts_role", "replica_events"]
    assert S.tables_for("minimal", "session", S.V1_OUTPUTS_SCHEMA) == ["actions", "ts_fleet", "ts_role"]
    assert S.tables_for("minimal", "request", passes=True)[-3:] == ["passes", "pass_entries", "pass_stages"]
    assert S.table_file("replica_events") == ("replica_events.parquet", "replica_events.v1")
    assert S.table_file("pp_replica_events", S.PP_OUTPUTS_SCHEMA) == ("pp_replica_events.parquet", "pp_replica_events.v1")
    assert S.table_file("pass_stages", S.V1_OUTPUTS_SCHEMA)[0] == "pp_stages.parquet"
    assert S.table_file("ts_replica", S.V1_OUTPUTS_SCHEMA)[1] == "ts_replica.v1" != S.table_file("ts_replica")[1]
    assert {"replica_id", "member_slot"} <= set(S.arrow_schema("ts_replica", []).names)
    assert not {"replica_id", "member_slot"} & set(S.arrow_schema("ts_replica", [], S.V1_OUTPUTS_SCHEMA).names)
    assert S.arrow_schema("passes", [], S.PP_OUTPUTS_SCHEMA).names[-2:] == ["pp_seq", "pp_step"]
    with pytest.raises(ValueError):
        S.table_file("requests", "outputs.v9")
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
    """Directories written before outputs.v3 (sweeps on main): a v2 PP run and a v1 run still
    validate, load through the v3-shaped readers next to a v3 run, and backfill."""
    from analysis import ledger, outputs
    from tools.planner import outputs as merge

    def make_pp(parent, level):
        d = MF.write_run(parent, "A", level, schema=S.V1_OUTPUTS_SCHEMA)
        manifest = d / "outputs.json"
        o = json.loads(manifest.read_text())
        assert o["schema"] == "outputs.v1" and S.validate_run_dir(d) == []
        assert not {"replica_events.parquet", "pp_replica_events.parquet"} & set(o["files"])
        assert o["files"]["ts_replica.parquet"]["schema"] == "ts_replica.v1"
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
        table = pa.Table.from_pylist(rows, schema=S.arrow_schema("pp_replica_events", [], S.PP_OUTPUTS_SCHEMA))
        name, schema = S.table_file("pp_replica_events", S.PP_OUTPUTS_SCHEMA)
        assert name == "pp_replica_events.parquet"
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
    v3 = MF.write_run(root, "B", "full")
    assert S.validate_run_dir(d) == S.validate_run_dir(v3) == []
    assert outputs.load_pp_replica_events is outputs.load_replica_events
    events = outputs.load_pp_replica_events(root)
    assert set(events["run_id"]) == {d.name, v3.name}  # the v2 file and the v3 file, one frame
    events = events[events["run_id"] == d.name].reset_index(drop=True)
    assert list(events["seq"]) == [0, 1, 2]
    assert list(events.iloc[2]["causal_instance_ids"]) == [0]
    lost = S.failure_record(events.iloc[2]["failure_json"])  # PpFailure read in the ReplicaLost shape
    assert lost["failures"] == [{"id": "0/test"}] and "failed" not in lost
    # ts_replica.v1 has one row per replica: member slot 0, no replica id
    ts = outputs.load_timeseries(root, "replica")
    old, new = ts[ts["run_id"] == d.name], ts[ts["run_id"] == v3.name]
    assert len(old) and (old["member_slot"] == 0).all() and old["replica_id"].isna().all()
    assert new["replica_id"].notna().all() and len(outputs.replica_rows(ts)) == len(ts)
    summary = json.loads((d / "summary.json").read_text())
    rep = S.role_replica_summaries(summary)["aggregated"]
    assert rep["init_s"] == 60 and rep["planned_width"] is None and "restart_s" not in rep
    assert ledger.summary_columns(summary)["replicas_aggregated_orphaned_replica_s"] == 1
    assert S.role_replica_summaries(json.loads((v3 / "summary.json").read_text()))["prefill"]["planned_width"] == 1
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


@pytest.mark.parametrize("schema", [S.PP_OUTPUTS_SCHEMA, S.OUTPUTS_SCHEMA])
def test_pp_ledger_counts_execution_loss_once_and_keeps_detached_vm_settlement(tmp_path, schema):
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
    name, sid = S.table_file("replica_events", schema)
    table = pa.Table.from_pylist([joined, invalidated, repaired], schema=S.arrow_schema("replica_events", [], schema))
    pq.write_table(table, tmp_path / name)
    (tmp_path / "outputs.json").write_text(json.dumps({"schema": schema, "files": {
        name: dict(schema=sid, rows=table.num_rows, bytes=(tmp_path / name).stat().st_size),
    }}))

    row = row_for_run(tmp_path)
    assert row["provider_losses"] == 2
    assert row["bill_refunded"] == pytest.approx(0.03)
    assert row["n_victims_recovered"] == 1
    first, second = json.loads(row["recovery"])
    assert (first["k"], first["k_serving"], first["kill_to_ready_s"]) == (1, 1, 9)
    assert (second["k"], second["k_serving"], second["victims"]) == (1, 0, [])


# ------------------------------------------------------------------------------ outputs.v3 (convergence.md §2g)
def _edit_summary(d, fn):
    s = json.loads((d / "summary.json").read_text())
    fn(s)
    (d / "summary.json").write_text(json.dumps(s))
    return S.validate_run_dir(d)


def test_v3_every_run_has_replica_history_and_summary(tmp_path):
    """Width-1 runs write the same replica artifacts as PP runs: one schema for every run."""
    for run, roles in ((A, ["aggregated"]), (B, ["prefill", "decode"])):
        o = json.loads((run / "outputs.json").read_text())
        s = json.loads((run / "summary.json").read_text())
        assert o["schema"] == S.OUTPUTS_SCHEMA == "outputs.v3"
        assert o["files"]["replica_events.parquet"]["schema"] == "replica_events.v1"
        assert o["files"]["ts_replica.parquet"]["schema"] == "ts_replica.v2"
        assert sorted(s["replicas"]) == sorted(roles) and "pp" not in s and "detection" not in s
        ev = S.read_table(run / "replica_events.parquet").to_pydict()
        assert set(ev["role"]) == set(roles) and set(ev["p"]) == {1}
        for role in roles:
            assert set(s["replicas"][role]) == S.REPLICA_SUMMARY_KEYS and s["replicas"][role]["planned_width"] == 1
    ev = S.read_table(A / "replica_events.parquet").to_pylist()
    lost = [e for e in ev if e["transition"] == "invalidated"]
    assert len(lost) == 1 and lost[0]["causal_instance_ids"] == [0]
    rec = S.failure_record(lost[0]["failure_json"])
    assert rec["failed_execution"] == {"replica": 0, "generation": 0} and rec["lead_zero"] is False
    # degraded = not serving at the planned width: here the orphaned and starting time
    a = json.loads((A / "summary.json").read_text())["replicas"]["aggregated"]
    assert a["degraded_replica_s"] > 0
    assert a["degraded_replica_s"] == pytest.approx(a["orphaned_replica_s"] + a["reconfiguring_replica_s"])


def test_v3_summary_replicas_rules(tmp_path):
    d = _copy(tmp_path)
    assert any("summary.replicas.aggregated.orphaned_replica_s: differs" in e for e in _edit_summary(
        d, lambda s: s["replicas"]["aggregated"].update(orphaned_replica_s=s["replicas"]["aggregated"]["orphaned_replica_s"] + 1)))
    d = _copy(tmp_path / "w")
    # a planned width of 2 makes all the width-1 serving time degraded
    assert any("degraded_replica_s: differs" in e for e in _edit_summary(
        d, lambda s: s["replicas"]["aggregated"].update(planned_width=2)))
    d = _copy(tmp_path / "k")
    assert any("keys" in e for e in _edit_summary(d, lambda s: s["replicas"]["aggregated"].pop("init_s")))
    d = _copy(tmp_path / "r")
    assert any("exactly the roles" in e for e in _edit_summary(d, lambda s: s.pop("replicas")))
    d = _copy(tmp_path / "p")
    assert any("summary.pp is replaced" in e for e in _edit_summary(d, lambda s: s.update(pp={})))
    d = _copy(tmp_path / "s")
    assert _edit_summary(d, lambda s: s["replicas"]["aggregated"].update(spotserve={"reshards": 1})) == []


def test_v3_summary_detection_rules(tmp_path):
    det = {"detect_s": 5.0, "deferred_kills": 2, "routed_to_dead": 3, "failed_at_detect": 1}
    counters = {k: v for k, v in det.items() if k != "detect_s"}

    def with_delay(s, detection):
        s["replicas"]["aggregated"]["detect_s"] = 5.0
        if detection is not None:
            s["detection"] = detection

    d = _copy(tmp_path)
    assert _edit_summary(d, lambda s: with_delay(s, dict(counters, by_role={"aggregated": det}))) == []
    assert any("summary.detection: present exactly" in e for e in _edit_summary(d, lambda s: s.pop("detection")))
    d = _copy(tmp_path / "z")  # no delay configured: the block must be absent
    assert any("summary.detection: present exactly" in e for e in _edit_summary(
        d, lambda s: s.update(detection=dict(counters, by_role={"aggregated": dict(det, detect_s=0.0)}))))
    d = _copy(tmp_path / "sum")
    assert any("not the sum over roles" in e for e in _edit_summary(
        d, lambda s: with_delay(s, dict(counters, routed_to_dead=9, by_role={"aggregated": det}))))
    d = _copy(tmp_path / "flat")  # the outputs.v2 form (flat, with detect_s) is not v3
    assert any("summary.detection" in e for e in _edit_summary(d, lambda s: with_delay(s, det)))
    # P/D: detection lists every role, including one without a delay
    d = _copy(tmp_path / "pd", B)
    zero = dict(det, detect_s=0.0, deferred_kills=0, routed_to_dead=0, failed_at_detect=0)

    def pd_delay(s, by_role):
        s["replicas"]["prefill"]["detect_s"] = 5.0
        s["detection"] = dict(counters, by_role=by_role)

    assert _edit_summary(d, lambda s: pd_delay(s, {"prefill": det, "decode": zero})) == []
    assert any("by_role over every role" in e for e in _edit_summary(d, lambda s: pd_delay(s, {"prefill": det})))


def test_v3_ts_replica_member_rows(tmp_path):
    d = _copy(tmp_path)
    col = lambda t, name, vals: t.set_column(t.schema.get_field_index(name), t.schema.field(name), pa.array(vals, t.schema.field(name).type))  # noqa: E731
    _rewrite(d, "ts_replica", lambda t: col(t, "replica_id", [r + 7 for r in t["replica_id"].to_pylist()]))
    assert any("differs from replica_events" in e for e in S.validate_run_dir(d))
    # A width-2 replica: two member rows per interval share the execution's counters.
    events = {"worker": [None, 4, 4], "replica_id": [9, 9, 9], "member_ids": [[20], [20, 21], [20, 21]]}
    base = {c.name: [0, 0] for c in S.TS_REPLICA}
    rep = dict(base, t_lo=[0.0, 0.0], t_hi=[10.0, 10.0], worker=[4, 4], replica_id=[9, 9], member_slot=[0, 1],
               instance=[20, 21], state=["serving", "noticed"], iters=[5, 5], busy_s=[2.5, 2.5])
    assert S._check_member_rows(rep, events) == []
    assert S._check_order("ts_replica", rep) == []
    assert any("counters differ" in e for e in S._check_member_rows(dict(rep, iters=[5, 6]), events))
    assert any("differs from replica_events" in e for e in S._check_member_rows(dict(rep, instance=[21, 20]), events))
    assert any("no attached or joined row" in e for e in S._check_member_rows(dict(rep, worker=[5, 5]), events))
    assert S._check_order("ts_replica", dict(rep, member_slot=[1, 0])) != []
    assert S._check_order("ts_replica", dict(rep, member_slot=[0, 0])) != []


def _pass_tables(widths, hop_on_last=False, drop_stage=False):
    passes = {c.name: [] for c in S.PASSES}
    stages = {c.name: [] for c in S.PASS_STAGES}
    entries = {c.name: [] for c in S.PASS_ENTRIES}
    for k, w in enumerate(widths):
        row = dict(pool=0, worker=k % 2, replica_id=k % 2, start_s=float(k), end_s=k + 0.5, entries=1, rows=1,
                   seq=k // 2, step=None)
        row["pass"] = k
        for c, v in row.items():
            passes[c].append(v)
        e = dict(copy=0, req_id=f"{k:08d}", prefill=False, context_tokens=8, num_tokens=1, num_output=1, outcome="live")
        e["pass"] = k
        for c, v in e.items():
            entries[c].append(v)
        for st in range(w - (1 if drop_stage and k == 1 else 0)):
            hop = st < w - 1 or hop_on_last
            srow = dict(stage=st, stages=w, tau_s=0.5 / w, compute_start_s=float(k), compute_end_s=k + 0.5,
                        hop_start_s=k + 0.1 if hop else None, hop_end_s=k + 0.2 if hop else None,
                        wire_bytes=64 if hop else None)
            srow["pass"] = k
            for c, v in srow.items():
                stages[c].append(v)
    return passes, entries, stages


def test_v3_pass_tables_at_every_width():
    """`--passes` at P = 1 writes one stage row per pass with null hop columns; P = 2 two rows."""
    tab = lambda name, d: pa.Table.from_pydict(d, schema=S.arrow_schema(name, []))  # noqa: E731
    for widths in ([1, 1, 1, 1], [2, 2, 2, 2], [2, 1, 2, 1]):
        passes, entries, stages = _pass_tables(widths)
        assert S.validate_table(tab("passes", passes), "passes", []) == []
        assert S.validate_table(tab("pass_stages", stages), "pass_stages", []) == []
        assert S._check_passes({"passes": passes, "pass_entries": entries, "pass_stages": stages}, ["aggregated"]) == []
        assert len(stages["pass"]) == sum(widths)
    _, _, stages = _pass_tables([1, 1], hop_on_last=True)
    assert any("hop columns" in e for e in S.validate_table(tab("pass_stages", stages), "pass_stages", []))
    # A stage prefix (pass 1 lists stage 0 of 2) is well-formed per table but needs a killed pass.
    passes, entries, stages = _pass_tables([2, 2, 2], drop_stage=True)
    assert S.validate_table(tab("pass_stages", stages), "pass_stages", []) == []
    t = {"passes": passes, "pass_entries": entries, "pass_stages": stages}
    assert any("not a killed pass" in e for e in S._check_passes(t, ["aggregated"]))
    # Stages must start at 0: dropping stage 0 instead leaves a pass listing stage 1 alone.
    _, _, full = _pass_tables([2, 2, 2])
    gap = {k: [v for j, v in enumerate(col) if j != 2] for k, col in full.items()}
    assert any("does not list stages" in e for e in S.validate_table(tab("pass_stages", gap), "pass_stages", []))
    passes, entries, stages = _pass_tables([1, 1, 1])
    t = {"passes": passes, "pass_entries": entries, "pass_stages": {k: v[:-1] for k, v in stages.items()}}
    assert any("must have its stage rows" in e for e in S._check_passes(t, ["aggregated"]))
    t = {"passes": dict(passes, seq=[0, 0, 0]), "pass_entries": entries, "pass_stages": stages}
    assert any("not strictly increasing" in e for e in S._check_passes(t, ["aggregated"]))
    t = {"passes": dict(passes, entries=[1, 2, 1]), "pass_entries": entries, "pass_stages": stages}
    assert any("passes.entries" in e for e in S._check_passes(t, ["aggregated"]))
    # the pre-v3 names still resolve, and passes.v1 keeps its own columns
    assert S.validate_table(tab("pass_stages", _pass_tables([2])[2]), "pp_stages", [], S.PP_OUTPUTS_SCHEMA) == []
    assert any("columns" in e for e in S.validate_table(tab("passes", passes), "passes", [], S.PP_OUTPUTS_SCHEMA))


def test_v3_killed_pass_lists_its_started_stages():
    """Review finding 7a: a P = 2 pass killed during stage 0 has one stage row declaring width 2
    and no hop (Rust `cut_pass_at_kill`); killed at stage 1 of 3, stage 0 carries its hop and
    the last listed stage may carry the hop in flight. Valid only when every entry is killed."""
    tab = lambda name, d: pa.Table.from_pydict(d, schema=S.arrow_schema(name, []))  # noqa: E731
    passes, entries, stages = _pass_tables([2, 2])
    # Pass 1 cut during stage 0: drop its stage-1 row and the hop out of stage 0.
    stages = {k: v[:3] for k, v in stages.items()}
    for c in ("hop_start_s", "hop_end_s", "wire_bytes"):
        stages[c][2] = None
    entries["outcome"][1] = "killed"
    entries["num_output"][1] = 0
    t = {"passes": passes, "pass_entries": entries, "pass_stages": stages}
    assert S.validate_table(tab("pass_stages", stages), "pass_stages", []) == []
    assert S._check_passes(t, ["aggregated"]) == []
    entries["outcome"][1] = "live"
    assert any("not a killed pass" in e for e in S._check_passes(t, ["aggregated"]))
    # P = 3 killed during the hop out of stage 1: rows 0, 1 both with hops.
    passes, entries, stages = _pass_tables([3])
    stages = {k: v[:2] for k, v in stages.items()}
    entries["outcome"][0] = "killed"
    t = {"passes": passes, "pass_entries": entries, "pass_stages": stages}
    assert S.validate_table(tab("pass_stages", stages), "pass_stages", []) == []
    assert S._check_passes(t, ["aggregated"]) == []
    # ... but a missing hop on a stage that is not the last listed one is still an error.
    for c in ("hop_start_s", "hop_end_s", "wire_bytes"):
        stages[c][0] = None
    assert any("hop columns" in e for e in S.validate_table(tab("pass_stages", stages), "pass_stages", []))
    # More rows than the declared width is malformed.
    _, _, stages = _pass_tables([2])
    stages = {k: v * 2 for k, v in stages.items()}
    stages["stage"] = [0, 1, 2, 3]
    assert any("does not list stages" in e for e in S.validate_table(tab("pass_stages", stages), "pass_stages", []))


def test_readers_present_pre_v3_pass_tables_in_v3_shape(tmp_path):
    from analysis import outputs

    root = tmp_path / "runs"
    d = MF.write_run(root, "A", "standard", schema=S.V1_OUTPUTS_SCHEMA)
    old = pa.Table.from_pydict({"pass": [0, 1], "pool": [0, 0], "worker": [0, 0], "start_s": [1.0, 2.0],
                                "end_s": [1.5, 2.5], "entries": [1, 1], "rows": [4, 4], "pp_seq": [0, 1],
                                "pp_step": [None, None]}, schema=S.arrow_schema("passes", [], S.V1_OUTPUTS_SCHEMA))
    stages = pa.Table.from_pydict(_pass_tables([2, 2])[2], schema=S.arrow_schema("pass_stages", []))
    o = json.loads((d / "outputs.json").read_text())
    for name, t in (("passes.parquet", old), ("pp_stages.parquet", stages)):
        pq.write_table(t, d / name)
        o["files"][name] = {"rows": t.num_rows, "bytes": (d / name).stat().st_size, "schema": "x"}
    (d / "outputs.json").write_text(json.dumps(o))
    v3 = MF.write_run(root, "B", "full")
    new, _, _ = _pass_tables([1, 1, 1])
    t = pa.Table.from_pydict(new, schema=S.arrow_schema("passes", []))
    pq.write_table(t, v3 / "passes.parquet")
    o = json.loads((v3 / "outputs.json").read_text())
    o["files"]["passes.parquet"] = {"rows": 3, "bytes": 1, "schema": "passes.v2"}
    (v3 / "outputs.json").write_text(json.dumps(o))
    ps = outputs.table_dataset(root, "passes").to_table().to_pandas()
    assert "pp_seq" not in ps.columns and len(ps) == 5
    got = ps[ps["run_id"] == d.name]
    assert got["seq"].tolist() == [0, 1] and got["replica_id"].isna().all()
    assert ps[ps["run_id"] == v3.name]["replica_id"].notna().all()
    for name in ("pass_stages", "pp_stages"):  # either name reads pp_stages.parquet of the old run
        st = outputs.table_dataset(root, name).to_table().to_pandas()
        assert len(st) == 4 and set(st["run_id"]) == {d.name}
    with pytest.raises(ValueError, match="unknown table"):
        outputs.table_dataset(root, "nope")
    idx = outputs.read_index(outputs.write_index(root).parent)
    old_rows = idx[idx["run_id"] == d.name].set_index("table")
    assert old_rows.loc["pass_stages", "file"] == "pp_stages.parquet" and old_rows.loc["ts_replica", "schema"] == "ts_replica.v1"


def test_merge_compares_replica_history_and_ignores_stale_names(tmp_path):
    from tools.planner import outputs as merge

    a = MF.write_run(tmp_path / "a", "A", "standard")
    b = MF.write_run(tmp_path / "b", "A", "full")
    assert merge.compare_run_dirs(a, b) == []
    _rewrite(b, "replica_events", lambda t: t.slice(0, t.num_rows - 1))
    assert any("replica_events.parquet: differs" in e for e in merge.compare_run_dirs(a, b))
    assert {"replica_events.parquet", "pp_replica_events.parquet", "pass_stages.parquet", "pp_stages.parquet"} <= set(
        merge.OUTPUT_TABLE_FILES)
