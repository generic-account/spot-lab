"""analysis.outputs (design outputs.md §7, WP A) against the WP S fixture (schemas.md §6.7.7)."""
import json
import math
import os
import shutil
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from analysis import ff_rebill as FR
from analysis import ledger as L
from analysis import outputs as O
from analysis.tests.fixtures.outputs_v1 import make_fixture as MF
from tools.common import outputs_schema as S

RUNS = MF.RUNS
A, B, C = "a0000000000000a1", "b0000000000000b2", "c0000000000000c3"
SLOS = ["interactive", "relaxed"]


def _summary(run):
    return json.loads((RUNS / run / "summary.json").read_text())


# ------------------------------------------------------------------------------ runs_table
def test_runs_table():
    rt = O.runs_table(RUNS).set_index("planner_key")
    assert list(rt.index) == ["pk_a", "pk_b", "pk_c"]
    assert rt["run_id"].tolist() == [A, B, C] and rt["source_run_id"].tolist() == [A, B, C]
    assert rt["level"].tolist() == ["standard", "full", "legacy"]
    assert rt.loc["pk_b", "workload_form"] == "session" and rt.loc["pk_b", "roles"] == ["prefill", "decode"]
    assert rt.loc["pk_a", "dt_replica_s"] == 10.0 and rt.loc["pk_c", "slo_names"] == SLOS
    assert rt.loc["pk_a", "candidate_key"] == "candA" and rt.loc["pk_a", "mode"] == "long_horizon"
    assert rt.loc["pk_a", "bill_total"] == pytest.approx(_summary(A)["bill"]["total"])
    assert "requests.parquet" in rt.loc["pk_a", "files"] and rt.loc["pk_c", "files"] == ["requests.jsonl.zst"]
    assert "hist_ttft" not in rt.columns


def test_unindexed_run_dir_is_listed(tmp_path):
    shutil.copytree(RUNS / A, tmp_path / A)
    rt = O.runs_table(tmp_path)
    assert rt["run_id"].tolist() == [A] and rt["planner_key"].isna().all() and rt["level"].tolist() == ["standard"]
    assert len(O.load_requests(tmp_path)) == 30


def test_level_from_outputs_json_not_index(tmp_path):
    """After backfill-outputs the index entry keeps outputs_level = legacy; outputs.json wins."""
    runs = tmp_path / "runs"
    shutil.copytree(RUNS, runs, ignore=shutil.ignore_patterns("__pycache__"))
    idx = [json.loads(l) for l in (runs / "index.jsonl").read_text().splitlines()]
    for e in idx:
        e["outputs_level"] = "legacy"
    (runs / "index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in idx))
    o = json.loads((runs / A / "outputs.json").read_text())
    o["backfilled_from"] = {"old_spotlab": "x", "new_spotlab": "y"}
    o["spotlab"] = "y"
    (runs / A / "outputs.json").write_text(json.dumps(o))
    rt = O.runs_table(runs).set_index("planner_key")
    assert rt["level"].tolist() == ["standard", "full", "legacy"]
    assert json.loads(rt.loc["pk_a", "backfilled_from"]) == o["backfilled_from"]
    assert O.load_requests(runs, [A])["final_s"].notna().any()  # read as v1, not converted


# ------------------------------------------------------------------------------ requests
def test_load_requests_v1_equals_parquet():
    req = O.load_requests(RUNS, [A])
    want = S.read_table(RUNS / A / "requests.parquet").to_pandas()
    assert req.columns[0] == "run_id" and (req["run_id"] == A).all()
    pd.testing.assert_frame_equal(req.drop(columns="run_id"), want, check_dtype=False)


def test_dataset_schema_union_and_pushdown():
    d = O.requests_dataset(RUNS)
    assert d.schema.field("status").type == pa.string() and "run_id" in d.schema.names
    assert all(d.schema.field(n).nullable for n in d.schema.names)
    t = d.to_table(columns=["run_id", "ttft_s"], filter=(ds.field("status") == "completed") & ds.field("counted"))
    assert set(t["run_id"].to_pylist()) == {A, B, C}
    req = O.load_requests(RUNS, [A, B], columns=["status", "slo_fail_interactive"], filter=ds.field("status") == "censored")
    assert list(req.columns) == ["run_id", "status", "slo_fail_interactive"]
    assert len(req) == 1 and req["slo_fail_interactive"].iloc[0] == 8


def test_dictionary_columns_and_missing_slo(tmp_path):
    """Rust writes dictionary<int32, string>; a run with other SLO names gets nulls."""
    shutil.copytree(RUNS / A, tmp_path / A)
    shutil.copytree(RUNS / B, tmp_path / B)
    t = pq.read_table(tmp_path / A / "requests.parquet")
    for c in ("status", "recovery_path"):
        t = t.set_column(t.schema.get_field_index(c), c, pc.dictionary_encode(t[c]))
    t = t.rename_columns([n.replace("slo_fail_relaxed", "slo_fail_batch") for n in t.column_names])
    pq.write_table(t, tmp_path / A / "requests.parquet")
    o = json.loads((tmp_path / A / "outputs.json").read_text())
    o["slo_names"] = ["interactive", "batch"]
    (tmp_path / A / "outputs.json").write_text(json.dumps(o))
    req = O.load_requests(tmp_path)
    assert {"slo_fail_interactive", "slo_fail_relaxed", "slo_fail_batch"} <= set(req.columns)
    a, b = req[req.run_id == A], req[req.run_id == B]
    assert a["slo_fail_relaxed"].isna().all() and b["slo_fail_batch"].isna().all() and a["slo_fail_batch"].notna().all()
    assert set(a["status"]) == {"completed", "timed_out", "censored"}


def test_legacy_requests_match_v1_run():
    """C is run A as an older binary wrote it: recorded columns agree after the f32 cast, the
    rest are null, slo_fail is recomputed exactly."""
    req = O.load_requests(RUNS, [A, C])
    a = req[req.run_id == A].drop(columns="run_id").reset_index(drop=True)
    c = req[req.run_id == C].drop(columns="run_id").reset_index(drop=True)
    never = ["class", "final_s", "output_tokens", "decode_cached_tokens", "num_preemptions", "buffer_s", "lost_s",
             "first_sched_s", "sched_s", "prefill_done_s", "handoff_done_s", "instance", "worker", "prefill_instance",
             "prefill_worker", "migration_bytes"]
    assert c[never].isna().all().all()
    same = [n for n in a.columns if n not in never]
    pd.testing.assert_frame_equal(c[same], a[same], check_dtype=False)


def test_legacy_slo_mask_rules():
    slo = {"name": "x", "ttft": {"a_s": 1.0, "b_s_per_input_token": 0.0}, "tpot_max_s": 0.05, "max_gap_g_s": 1.0}
    r = {"status": "completed", "ttft_s": 2.0, "tpot_s": 0.1, "max_gap_s": None, "input_tokens": 1, "slo_ok_by_L": {"x": False}}
    assert O.legacy_slo_mask(r, slo) == 3
    assert O.legacy_slo_mask(dict(r, status="timed_out"), slo) == 8
    # gap unrecorded (no patch 11) and recorded as failed although ttft/tpot pass: unknown
    assert O.legacy_slo_mask(dict(r, ttft_s=0.5, tpot_s=0.01), slo) is None
    assert O.legacy_slo_mask(dict(r, ttft_s=0.5, tpot_s=0.01, slo_ok_by_L={"x": True}), slo) == 0


def test_legacy_without_requests_file_warns(tmp_path):
    shutil.copytree(RUNS / C, tmp_path / C)
    (tmp_path / C / "requests.jsonl.zst").unlink()
    with pytest.warns(O.LegacyConversionWarning):
        assert len(O.load_requests(tmp_path)) == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(O.load_requests(tmp_path, legacy=False)) == 0


def test_legacy_sessions_and_flows(tmp_path):
    """Round-trip: write B's sessions / flows as the legacy JSON (§6.4) and convert back."""
    import zstandard

    d = tmp_path / "x0000000000000x9"
    shutil.copytree(RUNS / B, d)
    ses = S.read_table(d / "sessions.parquet").to_pylist()
    flows = S.read_table(d / "flows.parquet").to_pylist()
    leg_s = [{"id": f"{s['copy']}/{s['unit']}", **{k: s[k] for k in ("start_s", "turns_total", "turns_released",
              "turns_completed", "status", "makespan_s", "rec_makespan_s", "counted")},
              "slo_ok_by_L": {L: s[f"slo_fail_{L}"] == 0 for L in SLOS}} for s in ses]
    leg_f = []
    for f in flows:
        g = {k: v for k, v in f.items() if k not in ("copy", "req_id")}
        if f["req_id"] is not None:
            g["request"] = f"{f['copy']}/{f['req_id']}"
        leg_f.append(g)
    for name, rows in (("sessions", leg_s), ("flows", leg_f)):
        (d / f"{name}.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(
            "".join(json.dumps(r) + "\n" for r in rows).encode()))
    for f in ("outputs.json", "sessions.parquet", "flows.parquet"):
        (d / f).unlink()
    got_s = O.load_sessions(tmp_path).drop(columns="run_id")
    want_s = S.read_table(RUNS / B / "sessions.parquet").to_pandas()
    for L in SLOS:
        want_s[f"slo_fail_{L}"] = want_s[f"slo_fail_{L}"].where(want_s[f"slo_fail_{L}"] == 0)
    pd.testing.assert_frame_equal(got_s, want_s, check_dtype=False)
    got_f = O.load_flows(tmp_path).drop(columns="run_id")
    pd.testing.assert_frame_equal(got_f, S.read_table(RUNS / B / "flows.parquet").to_pandas(), check_dtype=False)
    assert O.runs_table(tmp_path)["level"].tolist() == ["legacy"]


# ------------------------------------------------------------------------------ time series
def test_timeseries_window_and_cost_reconciliation():
    fl = O.load_timeseries(RUNS, "fleet")
    assert set(fl.run_id) == {A, B}  # legacy runs have no series
    ro = O.load_timeseries(RUNS, "role")
    rep = O.load_timeseries(RUNS, "replica", [A])
    m = ro.merge(fl[["run_id", "t_lo", "in_window", "dt_s"]], on=["run_id", "t_lo"], suffixes=("", "_f"))
    assert len(m) == len(ro) and (m["in_window"] == m["in_window_f"]).all()
    assert np.allclose(m["dt_s"], m["dt_s_f"])
    for run in (A, B):
        cost = O.cost_by(ro[ro.run_id == run], by=["run_id"])["cost_total_usd"].iloc[0]
        tr = fl[(fl.run_id == run) & fl.in_window]["transfer_usd"].sum()
        assert cost + tr == pytest.approx(_summary(run)["bill"]["total"], rel=1e-9)
    w0, w1 = _summary(A)["window"]
    assert (rep["in_window"] == ((rep.t_lo >= w0) & (rep.t_hi <= w1))).all()
    win = O.load_timeseries(RUNS, "role", [A], columns=["cost_total_usd"], window_only=True)
    assert list(win.columns) == ["run_id", "cost_total_usd"] and len(win) == ro[(ro.run_id == A) & ro.in_window].shape[0]


def test_event_aligned_around_kill():
    fl = O.load_timeseries(RUNS, "fleet")
    ev = O.load_events(RUNS)
    al = O.event_aligned(fl, ev, kind="kill", window=(-20, 20))
    assert set(al.run_id) == {A} and al["t_rel"].tolist() == [-20.0, -10.0, 0.0, 10.0]
    assert (al.event_t == 60.0).all() and (al.event_idx == 0).all() and (al.event_instance == 0).all()
    req = O.load_requests(RUNS, [A])
    near = O.event_aligned(req, ev, kind=["notice"], window=(-10, 0))
    assert (near.release_s >= 40).all() and (near.release_s < 50).all() and len(near) > 0


# ------------------------------------------------------------------------------ events / instances
def test_load_events():
    ev = O.load_events(RUNS)
    a_inst = ev[(ev.run_id == A) & (ev.source == "instance_event")].drop(columns="run_id").reset_index(drop=True)
    c_inst = ev[(ev.run_id == C) & (ev.source == "instance_event")].drop(columns="run_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a_inst, c_inst)  # legacy events are filtered (used_pools.v2)
    assert len(S.read_jsonl(RUNS / C / "instance_events.jsonl")) > len(c_inst)
    acts = ev[(ev.run_id == A) & (ev.source == "action")]
    assert len(acts) == pq.read_metadata(RUNS / A / "actions.parquet").num_rows
    for run, g in ev.groupby("run_id"):
        assert g["t_s"].is_monotonic_increasing
    k = O.load_events(RUNS, [A], kinds=["kill", "policy_action"])
    assert set(k.kind) == {"kill", "policy_action"}
    assert k.loc[k.kind == "policy_action", "action"].notna().all()


def test_load_instances():
    inst = O.load_instances(RUNS)
    assert inst.groupby("run_id").size().to_dict() == {A: 3, B: 2, C: 3}
    a = inst[inst.run_id == A]
    assert a["bill_total"].sum() == pytest.approx(_summary(A)["bill"]["total"] - _summary(A)["bill"]["transfer"])


# ------------------------------------------------------------------------------ derived
def test_recompute_slo_matches_recorded():
    req = O.load_requests(RUNS, [A, B])
    for L in SLOS:
        p = O.slo_params(RUNS / A, L)
        r = O.recompute_slo(req, *p)
        assert (r["slo_fail"].to_numpy() == req[f"slo_fail_{L}"].to_numpy()).all()
        assert r.index.equals(req.index)
        assert (r["not_completed"] == (req.status != "completed")).all()
    loose = O.recompute_slo(req, 1e9, 0.0, 1e9, 1e9)["slo_fail"]
    assert set(loose[req.status == "completed"]) == {0}


def test_miss_reason_and_attainment():
    req = O.load_requests(RUNS, [A, C])
    a = req[req.run_id == A]
    mr = O.miss_reason(a, "interactive")
    assert ((mr == "met") == (a.slo_fail_interactive == 0)).all()
    assert set(mr[a.status != "completed"]) == {"timed_out", "censored"}
    assert set(mr[a.recovery_path.notna() & (a.slo_fail_interactive > 0) & (a.status == "completed")]) == \
        {"recovered:recomputed_at_kill"}
    ttft = mr[mr.str.startswith(("ttft", "all3"))]
    assert len(ttft) and ttft.str.contains(":").all()
    c = O.miss_reason(req[req.run_id == C], "interactive")
    assert not c.str.contains(":nan").any() and "ttft" in set(c)  # no timing split in legacy runs
    att = O.slo_attainment(req, "interactive", by=["run_id", O.length_bucket(req)])
    tot = att.groupby("run_id")[["n", "n_met"]].sum()
    sf = _summary(A)["slo_fail"]["interactive"]
    assert tot.loc[A, "n"] == sum(sf.values()) and tot.loc[A, "n_met"] == sf["met"]
    assert tot.loc[C].tolist() == tot.loc[A].tolist()
    hb = _summary(A)["hist_by"]["input_tokens"]["groups"]
    for _, row in att[att.run_id == A].iterrows():
        g = hb[row["input_tokens_bucket"]]
        assert row["n"] == g["n_counted"] and {k: row[k] for k in S.SLO_FAIL_CATEGORIES} == g["slo_fail"]["interactive"]


def test_ttft_parts_only_single_attempt():
    req = O.load_requests(RUNS, [A])
    p = O.ttft_parts(req)
    multi = req.attempts > 1
    assert p.loc[multi, ["prefill", "handoff"]].isna().all().all()
    done = (req.status == "completed") & ~multi
    assert (p.loc[done, ["buffer", "lost", "queue", "prefill"]].sum(axis=1) <= req.loc[done, "ttft_s"] + 1e-5).all()


def test_frontier_points():
    req = O.load_requests(RUNS, [A, B])
    fl = O.load_timeseries(RUNS, "fleet", [A, B])
    ro = O.load_timeseries(RUNS, "role", [A, B])
    f = O.frontier_points(req, fl, gpus={A: 16, B: 16}, ts_role=ro).set_index("run_id")
    w0, w1 = _summary(A)["window"]
    assert f.loc[A, "window_s"] == pytest.approx(w1 - w0)
    for run in (A, B):
        w = fl[(fl.run_id == run) & fl.in_window]
        secs = float((w.t_hi - w.t_lo).sum())
        assert f.loc[run, "tok_s_per_gpu"] == pytest.approx(w.committed_tokens.sum() / secs / 16)
    r = req[(req.run_id == A) & req.counted]
    assert f.loc[A, "delivered_tok_s_per_gpu"] == pytest.approx(r.delivered_tokens.sum() / (w1 - w0) / 16)
    done = r[(r.status == "completed") & r.tpot_s.notna()]
    assert f.loc[A, "user_tok_s_p50"] == pytest.approx(np.median(1.0 / done.tpot_s.astype("float64")))
    # scheduled work: all roles (P/D first tokens are emitted on prefill)
    wb = ro[(ro.run_id == B) & ro.in_window]
    assert f.loc[B, "scheduled_tokens"] == wb.output_tokens.sum()
    assert wb[wb.role == "decode"].output_tokens.sum() < f.loc[B, "committed_tokens"] <= f.loc[B, "scheduled_tokens"]
    with pytest.raises(ValueError):
        O.frontier_points(req, ro, gpus=16)  # ts_role in the ts_fleet slot


def test_join_and_errors():
    req = O.load_requests(RUNS, [A], join=True)
    assert {"planner_key", "candidate_key", "mode", "rep", "split"} <= set(req.columns)
    assert (req.planner_key == "pk_a").all()
    req = O.load_requests(RUNS, "pk_b", join=["bill_total", "level"])
    assert (req.planner_key == "pk_b").all() and (req.level == "full").all()
    with pytest.raises(KeyError):
        O.load_requests(RUNS, ["nope"])
    with pytest.raises(KeyError):
        O.load_requests(RUNS, [A], join=["no_such_column"])


def test_other_levels_and_outage(tmp_path):
    MF.write_run(tmp_path, "A", "minimal")
    MF.write_run(tmp_path, "O", "standard")
    assert len(O.load_requests(tmp_path)) == len(O.load_requests(tmp_path, ["d0000000000000d4"]))
    assert len(O.load_timeseries(tmp_path, "role", [A])) > 0
    assert len(O.load_timeseries(tmp_path, "replica", [A])) == 0  # not written at minimal
    rep = O.load_timeseries(tmp_path, "replica", ["d0000000000000d4"])
    assert not ((rep.t_lo >= 50) & (rep.t_lo < 60)).any()  # total outage: no rows
    req = O.load_requests(tmp_path, ["d0000000000000d4"])
    assert (req.buffer_s > 0).any() and req.loc[req.buffer_s > 0, "worker"].notna().all()


# ------------------------------------------------------------------------------ ff_rebill siblings
PROVIDER = """schema = "provider.v2"
[billing]
rules = "aws_linux_v1"
granularity_s = 1
minimum_s = 60
refund = { kind = "none" }

[[instance_type]]
name = "p5.48xlarge"
gpus = 8
on_demand_per_hour = 98.0

[[instance_type]]
name = "g6e.12xlarge"
gpus = 4
on_demand_per_hour = 10.0
"""


def _with_siblings(tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(RUNS, runs, ignore=shutil.ignore_patterns("__pycache__"))
    cands = {
        A: ({"policy": "drain", "aggregated": {"instance_type": "p5.48xlarge", "tp": 8, "replicas": 2, "spot_fraction": 0.5}},
            [{"candidate_key": "candA_allspot", "table": {"policy": "drain", "aggregated": {
                "instance_type": "p5.48xlarge", "tp": 8, "replicas": 2, "spot_fraction": 1.0}}}]),
        B: ({"policy": "drain", "prefill": {"instance_type": "p5.48xlarge", "tp": 8, "replicas": 1, "spot_fraction": 0.0},
             "decode": {"instance_type": "g6e.12xlarge", "tp": 4, "replicas": 1, "spot_fraction": 0.0}},
            [{"candidate_key": "candB_spotdec", "table": {"policy": "drain",
                "prefill": {"instance_type": "p5.48xlarge", "tp": 8, "replicas": 1, "spot_fraction": 0.0},
                "decode": {"instance_type": "g6e.12xlarge", "tp": 4, "replicas": 1, "spot_fraction": 1.0}}}]),
    }
    for run, (cand, _) in cands.items():
        import tomli_w

        cfg = MF_toml(runs / run / "run.toml")
        cfg["candidate"] = cand
        cfg["environment"] = {"discount": 0.6}
        (runs / run / "run.toml").write_text(tomli_w.dumps(cfg))
        (runs / run / "provider.toml").write_text(PROVIDER)
    idx = [json.loads(l) for l in (runs / "index.jsonl").read_text().splitlines()]
    for e in idx:
        if e["run_id"] in cands:
            e["meta"]["ff_siblings"] = cands[e["run_id"]][1]
    (runs / "index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in idx))
    return runs


def MF_toml(p):
    import tomllib

    return tomllib.loads(p.read_text())


def test_price_sums_is_sum_of_roles():
    t = {"prefill": {"instance_type": "a", "replicas": 3, "spot_fraction": 0.5, "standby": 1},
         "decode": {"instance_type": "b", "replicas": 4, "spot_fraction": 0.25, "standby": 2, "standby_market": "on_demand"}}
    pr, rpi = {"a": 7.0, "b": 3.0}, {"prefill": 1, "decode": 2}
    by = FR.price_sums_by_role(t, pr, 0.6, rpi)
    assert FR.price_sums(t, pr, 0.6, rpi) == (by["prefill"][0] + by["decode"][0], by["prefill"][1] + by["decode"][1], 5, 3)
    assert by["decode"] == (1 * 3.0 + 1 * 3.0 * 0.4, 2 * 3.0, 2, 2)


def test_ff_rebill_siblings(tmp_path):
    runs = _with_siblings(tmp_path)
    rt = O.runs_table(runs).set_index("planner_key")
    sa, sb = "pk_a+rebill:candA_allspot", "pk_b+rebill:candB_spotdec"
    assert {sa, sb} <= set(rt.index)
    assert pd.isna(rt.loc[sa, "run_id"]) and rt.loc[sa, "source_run_id"] == A and rt.loc[sb, "source_run_id"] == B
    assert rt.loc[sa, "candidate_key"] == "candA_allspot" and rt.loc[sa, "gpus"] == 16
    fa = (2 * 98.0 * 0.4) / (98.0 + 98.0 * 0.4)
    assert json.loads(rt.loc[sa, "rebill_factors"]) == {"aggregated": [pytest.approx(fa), 1.0]}
    fb = json.loads(rt.loc[sb, "rebill_factors"])
    assert fb == {"prefill": [1.0, 1.0], "decode": [pytest.approx(0.4), 1.0]}

    # requests and replica series are shared; selecting by planner key adds planner_key
    req = O.load_requests(runs, [sa, "pk_a"])
    assert req.groupby("planner_key").size().to_dict() == {"pk_a": 30, sa: 30}
    assert (req.run_id == A).all()
    rep = O.load_timeseries(runs, "replica", rt.loc[[sa]].reset_index())
    assert (rep.planner_key == sa).all() and len(rep) == pq.read_metadata(runs / A / "ts_replica.parquet").num_rows

    # role cost series: active categories × factor per role, standby × standby factor
    ro = O.load_timeseries(runs, "role", ["pk_a", sa, "pk_b", sb])
    for rep_k, sib_k, f in (("pk_a", sa, {"aggregated": fa}), ("pk_b", sb, {"prefill": 1.0, "decode": 0.4})):
        x = ro[ro.planner_key == rep_k].reset_index(drop=True)
        y = ro[ro.planner_key == sib_k].reset_index(drop=True)
        assert (x[["t_lo", "role", "output_tokens"]] == y[["t_lo", "role", "output_tokens"]]).all().all()
        for c in O.ACTIVE_COST_COLS:
            assert np.allclose(y[c], x[c] * x["role"].map(f))
        assert np.allclose(y["cost_total_usd"], y[list(O.COST_COLS[:5])].sum(axis=1) - y["cost_refunded_usd"])
    # one role: the rescaled series reconcile with the ledger's scalar re-bill of the sibling
    fl = O.load_timeseries(runs, "fleet", [sa], window_only=True)
    y = ro[(ro.planner_key == sa) & ro.in_window]
    for k in ("serving", "startup", "noticed", "refunded"):
        assert y[f"cost_{k}_usd"].sum() == pytest.approx(rt.loc[sa, f"bill_{k}"], rel=1e-9)
    assert y.cost_total_usd.sum() + fl.transfer_usd.sum() == pytest.approx(rt.loc[sa, "bill_total"], rel=1e-9)
    # the ledger expands the same siblings
    from analysis import ledger as L

    led = L.build(runs).set_index("planner_key")
    assert led.loc[sa, "bill_total"] == pytest.approx(rt.loc[sa, "bill_total"])


def test_rebill_row_subtracts_refunds(tmp_path):
    runs = _with_siblings(tmp_path)
    rt = O.runs_table(runs).set_index("planner_key")
    row = rt.loc["pk_a"]
    assert row["bill_refunded"] > 0
    sa = rt.loc["pk_a+rebill:candA_allspot"]
    items = sum(sa[f"bill_{k}"] for k in ("serving", "idle", "standby", "startup", "noticed", "transfer"))
    assert sa["bill_total"] == pytest.approx(items - sa["bill_refunded"])


# ------------------------------------------------------------------------------ index / compact CLI
def test_outputs_index_and_compact_cli(tmp_path, capsys):
    from analysis.__main__ import main

    runs = tmp_path / "runs"
    shutil.copytree(RUNS, runs, ignore=shutil.ignore_patterns("__pycache__"))
    assert main(["outputs", "index", str(runs)]) == 0
    idx = O.read_index(runs)
    a = idx[(idx.run_id == A)].set_index("table")
    assert set(a.index) == {"requests", "ts_fleet", "ts_role", "ts_replica", "actions", "replica_events"}
    assert a.loc["ts_replica", "schema"] == "ts_replica.v2"
    assert a.loc["requests", "rows"] == 30 and idx[idx.run_id == C]["level"].tolist() == ["legacy"]
    st = {s["column"]: s for s in a.loc["ts_fleet", "stats"]}
    fl = S.read_table(runs / A / "ts_fleet.parquet")
    assert st["t_lo"]["min"] == 0.0 and st["t_hi"]["max"] == max(fl["t_hi"].to_pylist()) and st["t_lo"]["null_count"] == 0

    out = tmp_path / "compact"
    assert main(["outputs", "compact", str(runs), "--out", str(out), "--tables", "requests,ts_role"]) == 0
    req = O.compact_dataset(out, "requests").to_table().to_pandas()
    assert sorted(req.groupby("run_id").size().to_dict().items()) == [(A, 30), (B, 5), (C, 30)]
    assert (out / "requests" / f"run_id={A}").is_dir() and not (out / "flows").exists()
    want = O.load_requests(runs).sort_values(["run_id", "copy", "req_id"]).reset_index(drop=True)
    got = req.sort_values(["run_id", "copy", "req_id"]).reset_index(drop=True)[want.columns]
    pd.testing.assert_frame_equal(got, want, check_dtype=False, check_categorical=False)


# ------------------------------------------------------------------------------ G1 review regressions (Neon, 0e8e4c3)
def _copy(tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(RUNS, runs, ignore=shutil.ignore_patterns("__pycache__"))
    return runs


def _index(runs):
    return [json.loads(l) for l in (runs / "index.jsonl").read_text().splitlines()]


def _write_index(runs, idx):
    (runs / "index.jsonl").write_text("".join(json.dumps(e) + "\n" for e in idx))


@pytest.mark.parametrize("load", [L.build, O.runs_table])
def test_run_index_ignores_only_torn_tail(tmp_path, capsys, load):
    runs = _copy(tmp_path)
    index = runs / "index.jsonl"
    expected = load(runs)
    healthy = index.read_bytes()
    torn = healthy + b'{"planner_key":"\xc3'
    index.write_bytes(torn)
    pd.testing.assert_frame_equal(load(runs), expected)
    assert "warning: ignoring unparsable last line" in capsys.readouterr().err
    assert index.read_bytes() == torn

    index.write_bytes(torn + b"\n" + healthy.splitlines()[0] + b"\n")
    with pytest.raises(ValueError, match="unparsable index line"):
        load(runs)


@pytest.mark.parametrize("load", [L.build, O.runs_table])
def test_run_v3_candidate_market_columns(tmp_path, load):
    runs = _copy(tmp_path)

    def write_candidate(run, candidate):
        cfg = runs / run / "run.toml"
        cfg.write_text(cfg.read_text().replace("run.v2", "run.v3") + candidate)

    for run, market in [(A, "spot"), (C, "on_demand")]:
        write_candidate(run, f"""
[candidate.aggregated]
instance_type = "p5.48xlarge"
tp = 4
replicas = 4
market_mix = [{{slot = "active", market = "{market}", count = 2}}]
""")
    write_candidate(B, """
[candidate.prefill]
market_mix = [
    {slot = "active", market = "spot", count = 1},
    {slot = "active", market = "on_demand", count = 2},
    {slot = "standby", market = "spot", count = 1},
    {slot = "standby", market = "on_demand", count = 2},
]
[candidate.decode]
market_mix = [
    {slot = "active", market = "on_demand", count = 1},
    {slot = "standby", market = "on_demand", count = 2},
    {slot = "standby", market = "spot", count = 0},
]
""")
    rt = load(runs).set_index("run_id")
    assert rt.loc[[A, C], "aggregated_spot_fraction"].tolist() == [1.0, 0.0]
    assert rt.loc[[A, C], "aggregated_standby"].tolist() == [0, 0]
    assert rt.loc[B, "prefill_spot_fraction"] == pytest.approx(1 / 3)
    assert rt.loc[B, "prefill_standby"] == 3
    assert rt.loc[B, "prefill_standby_market"] == "mixed"
    assert rt.loc[B, "decode_spot_fraction"] == 0.0
    assert rt.loc[B, "decode_standby"] == 2
    assert rt.loc[B, "decode_standby_market"] == "on_demand"


def test_g1_01_sizing_probes_stay_excluded(tmp_path):
    from analysis import ledger as L

    runs = _copy(tmp_path)
    idx = _index(runs)
    idx[0]["meta"]["stage"] = "sizing"  # pk_a: a sizing probe outside the (absent) main plan
    _write_index(runs, idx)
    assert A not in set(L.build(runs)["run_id"])
    assert A not in set(O.runs_table(runs)["run_id"])
    assert A not in set(O.load_requests(runs)["run_id"])
    assert A not in set(O.load_timeseries(runs, "role")["run_id"])
    assert A not in set(O.read_index(O.write_index(runs).parent)["run_id"])
    assert A not in set(O.compact_dataset(_compacted(runs, tmp_path / "c"), "requests").to_table()["run_id"].to_pylist())


def _compacted(runs, out, tables=("requests",)):
    O.compact(runs, out, list(tables))
    return out


def test_g1_02_filter_sees_rescaled_and_derived_values(tmp_path):
    runs = _with_siblings(tmp_path)
    sb = "pk_b+rebill:candB_spotdec"
    rep = O.load_timeseries(runs, "role", ["pk_b"])
    sib = O.load_timeseries(runs, "role", [sb])
    d_rep, d_sib = rep[rep.role == "decode"].cost_total_usd, sib[sib.role == "decode"].cost_total_usd
    thr = float((d_rep[d_rep > 0].min() + d_sib[d_sib > 0].max()) / 2)
    assert d_sib.max() < thr < d_rep[d_rep > 0].min()  # the scenario: rep passes, sibling does not
    f = (ds.field("role") == "decode") & (ds.field("cost_total_usd") > thr)
    assert len(O.load_timeseries(runs, "role", [sb], filter=f)) == 0
    assert len(O.load_timeseries(runs, "role", ["pk_b"], filter=f)) == (d_rep > thr).sum()
    # filters on derived columns (ts_role / ts_replica)
    for scope in ("role", "replica"):
        a = O.load_timeseries(RUNS, scope, [A], filter=ds.field("in_window"))
        b = O.load_timeseries(RUNS, scope, [A], window_only=True)
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
        assert len(O.load_timeseries(RUNS, scope, [A], filter=ds.field("dt_s") < 10)) > 0


def _second_rep(runs):
    """A second replication of run A (same candidate, identical data) under pk_a2."""
    a2 = "a0000000000000a2"
    shutil.copytree(runs / A, runs / a2)
    idx = _index(runs)
    e = dict(idx[0], planner_key="pk_a2", run_id=a2, dir=a2, meta=dict(idx[0]["meta"], rep=1))
    _write_index(runs, idx + [e])
    return a2


def test_g1_03_frontier_sums_windows_across_reps(tmp_path):
    runs = _copy(tmp_path)
    _second_rep(runs)
    req = O.load_requests(runs, ["pk_a", "pk_a2"], join=["candidate_key"])
    fl = O.load_timeseries(runs, "fleet", ["pk_a", "pk_a2"])
    ro = O.load_timeseries(runs, "role", ["pk_a", "pk_a2"])
    one = O.frontier_points(req[req.planner_key == "pk_a"], fl[fl.planner_key == "pk_a"], 16,
                            ts_role=ro[ro.planner_key == "pk_a"]).iloc[0]
    both = O.frontier_points(req, fl, 16, by=["candidate_key"], ts_role=ro).iloc[0]
    assert both["n_runs"] == 2 and both["window_s"] == pytest.approx(2 * one["window_s"])
    for c in ("tok_s_per_gpu", "delivered_tok_s_per_gpu", "scheduled_tok_s_per_gpu", "user_tok_s_p50"):
        assert both[c] == pytest.approx(one[c])
    assert both["window_s"] == pytest.approx(140.0)


def test_g1_04_runs_table_selection_roundtrip(tmp_path):
    runs = _copy(tmp_path)
    idx = _index(runs)
    idx.append({"planner_key": "pk_skip", "run_id": None, "dir": None, "status": "skipped", "reason": "ff infeasible",
                "meta": {"candidate_key": "candS", "mode": "long_horizon"}})
    idx[1]["status"] = "infeasible"  # pk_b: its sibling has no data
    idx[1]["meta"]["ff_siblings"] = [{"candidate_key": "candB2", "table": {"policy": "drain"}}]
    _write_index(runs, idx)
    for name in ("d0000000000000d4", "e0000000000000e5"):  # two unindexed run dirs
        shutil.copytree(RUNS / A, runs / name)
    rt = O.runs_table(runs)
    assert {"pk_skip", "pk_b+rebill:candB2"} <= set(rt.planner_key.dropna())
    req = O.load_requests(runs, rt)
    assert set(req.run_id) == {A, B, C, "d0000000000000d4", "e0000000000000e5"}
    assert len(O.load_requests(runs, ["pk_skip", "pk_b+rebill:candB2"])) == 0
    j = O.load_requests(runs, ["pk_a", "d0000000000000d4"], join=True)
    assert len(j) == 60 and j.groupby("run_id").size().to_dict() == {A: 30, "d0000000000000d4": 30}
    assert j.loc[j.run_id == A, "candidate_key"].eq("candA").all()
    with pytest.raises(KeyError):
        O.load_requests(runs, ["pk_unknown"])


def test_g1_05_aggregates_do_not_merge_siblings(tmp_path):
    runs = _with_siblings(tmp_path)
    rt = O.runs_table(runs)
    sel = rt[rt.source_run_id == A]
    ro = O.load_timeseries(runs, "role", sel)
    c = O.cost_by(ro).set_index("planner_key")
    assert set(c.index) == {"pk_a", "pk_a+rebill:candA_allspot"}
    assert c.loc["pk_a", "cost_total_usd"] == pytest.approx(O.cost_by(O.load_timeseries(runs, "role", [A]))
                                                          .cost_total_usd.iloc[0])
    req = O.load_requests(runs, sel)
    att = O.slo_attainment(req, "interactive").set_index("planner_key")
    n = O.slo_attainment(O.load_requests(runs, [A]), "interactive").n.iloc[0]
    assert att.n.tolist() == [n, n]
    ev = O.load_events(runs, sel)
    fl = O.load_timeseries(runs, "fleet", [A])
    al = O.event_aligned(fl, ev, "kill", (-20, 20))
    assert len(al) == 4 and set(al.event_idx) == {0}
    keyed = O.event_aligned(O.load_timeseries(runs, "fleet", sel), ev, "kill", (-20, 20))
    assert keyed.groupby("planner_key").size().tolist() == [4, 4] and set(keyed.event_idx) == {0}


def test_g1_06_timeseries_derived_columns_and_fleet_window():
    ro = O.load_timeseries(RUNS, "role", [A], columns=["t_lo", "role", "dt_s", "in_window", "cost_total_usd"])
    assert list(ro.columns) == ["run_id", "t_lo", "role", "dt_s", "in_window", "cost_total_usd"]
    rp = O.load_timeseries(RUNS, "replica", [A], columns=["in_window"], window_only=True)
    assert list(rp.columns) == ["run_id", "in_window"] and rp.in_window.all()
    fl = O.load_timeseries(RUNS, "fleet", [A], columns=["transfer_usd"], window_only=True)
    assert list(fl.columns) == ["run_id", "transfer_usd"]
    assert fl.transfer_usd.sum() == pytest.approx(_summary(A)["bill"]["transfer"])


def test_g1_07_sibling_candidate_columns_without_summary(tmp_path):
    runs = _with_siblings(tmp_path)
    for summary in (False, True):
        rt = O.runs_table(runs, summary=summary).set_index("planner_key")
        assert rt.loc["pk_a+rebill:candA_allspot", "aggregated_spot_fraction"] == 1.0
        assert rt.loc["pk_a", "aggregated_spot_fraction"] == 0.5
        assert rt.loc["pk_b+rebill:candB_spotdec", "decode_spot_fraction"] == 1.0


def test_g1_08_compact_streams_and_drops_deleted_runs(tmp_path, monkeypatch):
    runs = _copy(tmp_path)
    seen = []
    real = ds.write_dataset

    def spy(data, *a, **k):
        seen.append(type(data))
        return real(data, *a, **k)

    monkeypatch.setattr(ds, "write_dataset", spy)
    out = _compacted(runs, tmp_path / "c", ("requests", "ts_role"))
    assert seen[0] is not pa.Table and isinstance(seen[0], type) and issubclass(seen[0], ds.Dataset)
    assert set(O.compact_dataset(out, "requests").to_table()["run_id"].to_pylist()) == {A, B, C}
    shutil.rmtree(runs / B)
    _write_index(runs, [e for e in _index(runs) if e["run_id"] != B])
    _compacted(runs, out, ("requests", "ts_role"))
    for t in ("requests", "ts_role"):
        assert B not in set(O.compact_dataset(out, t).to_table()["run_id"].to_pylist())
    assert not (out / "requests" / f"run_id={B}").exists()


def test_g1_09_relative_runs_dir_absolute_entry_dirs(tmp_path, monkeypatch):
    runs = _copy(tmp_path)
    idx = _index(runs)
    for e in idx:
        e["dir"] = str((runs / e["dir"]).resolve())
    _write_index(runs, idx)
    monkeypatch.chdir(tmp_path)
    req = O.load_requests("runs", [A, B])
    assert set(req.run_id) == {A, B}
    assert set(O.load_timeseries(Path("runs"), "role")["run_id"]) == {A, B}


def test_g1_10_no_stale_outputs_cache(tmp_path):
    runs = _copy(tmp_path)
    O.write_index(runs)
    p = runs / A / "outputs.json"
    st = p.stat()
    o = json.loads(p.read_text())
    o["spotlab"] = "fixturX"  # same length, mtime preserved (cp -p style)
    p.write_text(json.dumps(o, indent=2, sort_keys=True) + "\n")
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert p.stat().st_size == st.st_size
    assert O.runs_table(runs).set_index("planner_key").loc["pk_a", "spotlab"] == "fixturX"
    idx = O.read_index(O.write_index(runs).parent)
    assert json.loads(idx[idx.run_id == A].outputs_json.iloc[0])["spotlab"] == "fixturX"
    (runs / O.INDEX_FILE).write_text("corrupt")  # loaders never read the index
    assert len(O.load_requests(runs, [A])) == 30


def test_g1_11_frontier_keyed_req_unkeyed_series():
    req = O.load_requests(RUNS, [A], join=True)
    f = O.frontier_points(req, O.load_timeseries(RUNS, "fleet", [A]), gpus=16,
                          ts_role=O.load_timeseries(RUNS, "role", [A]))
    assert f.run_id.tolist() == [A] and f.tok_s_per_gpu.iloc[0] > 0


def test_g1_12_recompute_slo_needs_threshold_columns():
    req = O.load_requests(RUNS, [A], columns=["status", "input_tokens", "ttft_s"])
    with pytest.raises(KeyError, match="tpot_s"):
        O.recompute_slo(req, *O.slo_params(RUNS / A, "interactive"))
    r = O.recompute_slo(req, 1.0, 0.0, math.inf, math.inf)  # TTFT-only SLO: fine
    assert len(r) == 30


def test_g1_13_miss_reason_nullable_mask():
    req = O.load_requests(RUNS, [A])
    req["slo_fail_interactive"] = req["slo_fail_interactive"].astype("UInt8")
    req.loc[0, "slo_fail_interactive"] = pd.NA
    mr = O.miss_reason(req, "interactive")
    assert mr.iloc[0] == "unknown" and (mr.iloc[1:] != "unknown").all()


def test_g1_14_no_ttft_split_on_partial_decomposition():
    full = O.load_requests(RUNS, [A])
    part = O.load_requests(RUNS, [A], columns=["status", "attempts", "recovery_path", "slo_fail_interactive", "buffer_s"])
    mf, mp = O.miss_reason(full, "interactive"), O.miss_reason(part, "interactive")
    assert (mf == "ttft:prefill").any()
    assert not mp.str.contains(":buffer").any()
    assert (mp[mf.str.startswith("ttft")] == mf[mf.str.startswith("ttft")].str.split(":").str[0]).all()
    # retried requests (prefill_done unreliable) get no suffix either
    retried = full[(full.attempts > 1)].assign(recovery_path=None)
    assert not O.miss_reason(retried, "interactive").str.contains(":").any()


def test_g1_15_load_events_empty_schema_and_string_kinds(tmp_path):
    ev = O.load_events(RUNS, [A], kinds="kill")
    assert ev.kind.tolist() == ["kill"]
    e = O.load_events(RUNS, [B], kinds=["nothing"])
    full = O.load_events(RUNS, [A])
    assert list(e.columns) == list(full.columns) and len(e) == 0
    assert list(full.columns).count("dst_instance") == 1 and list(full.columns).count("event_id") == 1
    empty = tmp_path / "x"
    empty.mkdir()
    assert list(O.load_events(empty).columns) == list(full.columns)


def test_g1_16_gpus_count_pp():
    assert O._gpus_of({"aggregated": {"replicas": 2, "tp": 8, "pp": 2}}) == 32
    assert O._gpus_of({"prefill": {"replicas": 1, "tp": 4}, "decode": {"replicas": 3, "tp": 2, "pp": 1}}) == 10


def test_gpus_count_billed_standby_and_packing(tmp_path):
    g = {"p5.48xlarge": 8, "g6e.12xlarge": 4}
    # standby instances are billed GPUs (overprovision_fallback): 2 active + 1 standby p5 = 24
    assert O._gpus_of({"aggregated": {"instance_type": "p5.48xlarge", "replicas": 2, "tp": 8, "standby": 1}}, g) == 24
    assert O._gpus_of({"aggregated": {"instance_type": "p5.48xlarge", "replicas": 2, "tp": 8, "market_mix": [
        {"slot": "active", "market": "spot", "count": 2}, {"slot": "standby", "market": "on_demand", "count": 2}]}},
        g) == 32
    # packed replicas: 6 TP1 replicas on 4-GPU instances need 2 instances = 8 billed GPUs
    assert O._gpus_of({"aggregated": {"instance_type": "g6e.12xlarge", "replicas": 6, "tp": 1}}, g) == 8
    # PP groups: replicas × PP instances
    assert O._gpus_of({"aggregated": {"instance_type": "p5.48xlarge", "replicas": 2, "tp": 8, "pp": 2}}, g) == 32
    # unknown type: replicas × TP × PP, standby as one replica's GPUs each
    assert O._gpus_of({"aggregated": {"instance_type": "x", "replicas": 2, "tp": 2, "standby": 1}}, g) == 6
    (tmp_path / "provider.toml").write_text('[[instance_type]]\nname = "p5.48xlarge"\ngpus = 8\n')
    assert O._instance_gpus(tmp_path) == {"p5.48xlarge": 8}


def test_rebill_per_role_reconciles_ledger_and_series(tmp_path):
    """P/D sibling with a different per-role factor: the ledger's scalar re-bill (per role, from
    instances.jsonl) equals Σ in-window rescaled ts_role costs per category."""
    from analysis import ledger as L

    runs = _with_siblings(tmp_path)
    sb = "pk_b+rebill:candB_spotdec"
    rt = O.runs_table(runs).set_index("planner_key")
    led = L.build(runs).set_index("planner_key")
    ro = O.load_timeseries(runs, "role", [sb], window_only=True)
    fl = O.load_timeseries(runs, "fleet", [sb], window_only=True)
    for k in ("serving", "idle", "standby", "startup", "noticed", "refunded"):
        assert ro[f"cost_{k}_usd"].sum() == pytest.approx(rt.loc[sb, f"bill_{k}"], rel=1e-9, abs=1e-12)
        assert led.loc[sb, f"bill_{k}"] == pytest.approx(rt.loc[sb, f"bill_{k}"], rel=1e-12, abs=1e-12)
    assert ro.cost_total_usd.sum() + fl.transfer_usd.sum() == pytest.approx(rt.loc[sb, "bill_total"], rel=1e-9)
    # the fleet-wide ratio would not reconcile here (roles with different prices and factors)
    a0 = 98.0 + 10.0
    a1 = 98.0 + 10.0 * 0.4
    assert rt.loc["pk_b", "bill_serving"] * a1 / a0 != pytest.approx(rt.loc[sb, "bill_serving"], rel=1e-6)


# ------------------------------------------------------------------------------ G1 round 2 (Neon, 202c672)
def test_g1r2_01_compact_bounds_open_files(tmp_path, monkeypatch):
    """One partition per run: compact must cap open files (pyarrow defaults to 1024 = ulimit -n)."""
    runs = _copy(tmp_path)
    seen = []
    real = ds.write_dataset

    def spy(data, *a, **k):
        seen.append(k.get("max_open_files"))
        return real(data, *a, **k)

    monkeypatch.setattr(ds, "write_dataset", spy)
    _compacted(runs, tmp_path / "c", ("requests",))
    assert seen and all(m is not None and m <= 128 for m in seen)


def test_g1r2_02_event_aligned_keeps_simultaneous_actions():
    fl = O.load_timeseries(RUNS, "fleet", [A])
    ev = O.load_events(RUNS, [A])
    for kind in ("policy_action", "resubmit"):
        n = int((ev.kind == kind).sum())
        al = O.event_aligned(fl, ev, kind, (-1e9, 1e9))
        assert al.event_idx.nunique() == n, kind  # simultaneous distinct actions all kept
    assert (ev.kind == "resubmit").sum() == 2 and ev[ev.kind == "resubmit"].t_s.nunique() == 1


def test_g1r2_03_aggregates_keep_unindexed_runs_apart(tmp_path):
    runs = _copy(tmp_path)
    for name in ("d0000000000000d4", "e0000000000000e5"):
        shutil.copytree(RUNS / A, runs / name)
    rt = O.runs_table(runs)
    c = O.cost_by(O.load_timeseries(runs, "role", rt))
    one = O.cost_by(O.load_timeseries(runs, "role", [A])).cost_total_usd.iloc[0]
    un = c[c.planner_key.isna()]
    assert sorted(un.run_id) == ["d0000000000000d4", "e0000000000000e5"]
    assert un.cost_total_usd.tolist() == pytest.approx([one, one])
    att = O.slo_attainment(O.load_requests(runs, rt), "interactive")
    n = O.slo_attainment(O.load_requests(runs, [A]), "interactive").n.iloc[0]
    assert att[att.planner_key.isna()].n.tolist() == [n, n]


def test_g1r2_04_sibling_spec_without_summary(tmp_path):
    runs = _with_siblings(tmp_path)
    sa = "pk_a+rebill:candA_allspot"
    a = O.runs_table(runs, summary=True).set_index("planner_key").loc[sa, "aggregated_spec"]
    b = O.runs_table(runs, summary=False).set_index("planner_key").loc[sa, "aggregated_spec"]
    assert a == b == "off"
