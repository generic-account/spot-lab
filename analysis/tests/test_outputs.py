"""analysis.outputs (design outputs.md §7, WP A) against the WP S fixture (schemas.md §6.7.7)."""
import json
import math
import shutil
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from analysis import ff_rebill as FR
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
    ro = O.load_timeseries(RUNS, "role", [A, B])
    f = O.frontier_points(req, ro, gpus={A: 16, B: 16}).set_index("run_id")
    w0, w1 = _summary(A)["window"]
    assert f.loc[A, "window_s"] == pytest.approx(w1 - w0)
    r = req[(req.run_id == A) & req.counted]
    assert f.loc[A, "delivered_tok_s_per_gpu"] == pytest.approx(r.delivered_tokens.sum() / (w1 - w0) / 16)
    done = r[(r.status == "completed") & r.tpot_s.notna()]
    assert f.loc[A, "user_tok_s_p50"] == pytest.approx(np.median(1.0 / done.tpot_s.astype("float64")))
    dec = ro[(ro.run_id == B) & ro.in_window & (ro.role == "decode")]
    assert f.loc[B, "output_tokens"] == dec.output_tokens.sum()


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
PROVIDER = """[[instance_type]]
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
    assert set(a.index) == {"requests", "ts_fleet", "ts_role", "ts_replica", "actions"}
    assert a.loc["requests", "rows"] == 30 and idx[idx.run_id == C]["level"].tolist() == ["legacy"]
    st = {s["column"]: s for s in a.loc["ts_fleet", "stats"]}
    fl = S.read_table(runs / A / "ts_fleet.parquet")
    assert st["t_lo"]["min"] == 0.0 and st["t_hi"]["max"] == max(fl["t_hi"].to_pylist()) and st["t_lo"]["null_count"] == 0
    # the loaders use the index, and fall back to outputs.json for a run changed since
    assert O.load_requests(runs).groupby("run_id").size().to_dict() == {A: 30, B: 5, C: 30}
    o = json.loads((runs / A / "outputs.json").read_text())
    o["slo_names"] = ["interactive"]
    (runs / A / "outputs.json").write_text(json.dumps(o))
    assert O._read_index_file(runs).keys() == {B, C}
    assert "slo_fail_relaxed" in O.load_requests(runs, [B]).columns
    shutil.rmtree(runs / A)
    shutil.copytree(RUNS / A, runs / A)

    out = tmp_path / "compact"
    assert main(["outputs", "compact", str(runs), "--out", str(out), "--tables", "requests,ts_role"]) == 0
    req = O.compact_dataset(out, "requests").to_table().to_pandas()
    assert sorted(req.groupby("run_id").size().to_dict().items()) == [(A, 30), (B, 5), (C, 30)]
    assert (out / "requests" / f"run_id={A}").is_dir() and not (out / "flows").exists()
    want = O.load_requests(runs).sort_values(["run_id", "copy", "req_id"]).reset_index(drop=True)
    got = req.sort_values(["run_id", "copy", "req_id"]).reset_index(drop=True)[want.columns]
    got["run_id"] = got["run_id"].astype(str)
    pd.testing.assert_frame_equal(got, want, check_dtype=False, check_categorical=False)
