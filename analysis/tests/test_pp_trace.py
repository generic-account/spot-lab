"""Pass replay (analysis/pp_trace.py): the rule-derived replay and the checks that must catch a run
whose timing does not follow the sync V1 Q = P pipeline."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis import pp_trace as PT

ms = 1e-3


def backlog(n_req, rounds):
    """n_req requests all arrived at 0, decoding in fixed groups: pass k serves group k % n_req."""
    return [[k % n_req] for k in range(rounds)], np.zeros(n_req)


def test_replay_counterexample_needs_both_ends_ready():
    """Review counterexample: PP2, alternating batches with 2 ms and 1 ms per stage, 1 ms hops. The
    busiest-stage and slowest-cycle bounds both give 5 ms per round; the replay gives 6 ms."""
    req, arr = backlog(2, 12)
    taus = [[2 * ms, 2 * ms] if k % 2 == 0 else [ms, ms] for k in range(12)]
    r = PT.replay(req, arr, taus, [ms] * 12, P=2)
    assert r["diverged"] is None
    period = np.diff(r["retire"][4::2])
    assert np.allclose(period, 6 * ms)


def test_replay_q1_runner_and_stall_change_submit_times():
    """A runner with an effective queue depth of 1, or a stall, moves submissions: the rule (Q = P)
    replay disagrees with them in absolute time."""
    req, arr = backlog(3, 20)
    taus = [[2 * ms, 2 * ms]] * 20
    q2 = PT.replay(req, arr, taus, [0.5 * ms] * 20, P=2)
    q1 = PT.replay(req, arr, taus, [0.5 * ms] * 20, P=2, Q=1)
    assert np.abs(q1["submit"] - q2["submit"]).max() > ms
    stalled = q2["submit"].copy()
    stalled[10:] += 3 * ms
    assert not PT._err(q2["submit"], stalled)["pass"] and PT._err(q2["submit"], q2["submit"])["pass"]


def test_replay_idle_waits_for_arrivals_and_chunks_continue_in_flight():
    """Nothing in flight: the loop waits for the next arrival (explained idle time). A non-final
    prefill chunk does not hold its request: its next chunk is formed while it is in flight."""
    req = [[0], [1]]
    r = PT.replay(req, np.array([0.0, 5.0]), [[ms, ms]] * 2, [0.0] * 2, P=2)
    assert r["submit"][1] == 5.0
    req = [[0], [0], [1]]
    taus = [[ms, ms]] * 3
    held = PT.replay(req, np.zeros(2), taus, [0.0] * 3, P=2)
    assert held["diverged"] is None and held["submit"][1] == held["retire"][0]
    cont = PT.replay(req, np.zeros(2), taus, [0.0] * 3, P=2, cont=[[True], [False], [False]])
    assert cont["submit"][1] == 0.0
    # pass 1 needs request 0 (in flight) and request 1 (free): a formation the rule cannot make
    bad = PT.replay([[0], [0, 1]], np.zeros(2), [[ms, ms]] * 2, [0.0] * 2, P=2)
    assert bad["diverged"]["pass"] == 1


def test_vllm_capture_sizes_and_wire_bytes():
    assert PT.vllm_capture_sizes(256, 8192)[:6] == [1, 2, 4, 8, 16, 24]
    assert PT.vllm_capture_sizes(1024, 8192)[-1] == 512 and PT.vllm_capture_sizes(16, 8192)[-1] == 32
    cfg = {"engine": {"model": "x/llama-3.1-70b.toml", "scheduler": {"max_num_seqs": 256}}}
    w = PT.wire_model(cfg)
    assert w(9) == 16 * 2 * 8192 * 2 and w(600) == 600 * 2 * 8192 * 2
    with pytest.raises(KeyError):
        PT.wire_model({"engine": {"model": "unknown.toml"}})


# ------------------------------------------------------------------------------ end to end
def _run_dir(tmp_path, P=2, perturb=None, legacy=False):
    """A synthetic --passes run (schemas §6.7.9) of a 70B PP2 replica written from the rule replay
    itself, then optionally perturbed the way a broken simulator would differ. ``legacy``: the
    directory as a binary older than outputs.v3 wrote it (``pp_stages.parquet``, ``pp_seq``)."""
    n_req, rounds = 4, 40
    arr = np.zeros(n_req)
    # requests {0, 2} and {1, 3} alternate
    req = [[0, 2] if k % 2 == 0 else [1, 3] for k in range(rounds)]
    T = np.array([4 * ms if k % 2 == 0 else 3 * ms for k in range(rounds)])
    taus = [[t / P] * P for t in T]
    hop = {"latency_s": 1e-4, "rate_Bps": 1e9}
    w = PT.wire_model({"engine": {"model": "m/llama-3.1-70b.toml", "scheduler": {"max_num_seqs": 256}}})
    x = [hop["latency_s"] + w(2) / hop["rate_Bps"]] * rounds
    r = PT.replay(req, arr, taus, x, P=P)
    passes, rows, stages = [], [], []
    for k in range(rounds):
        passes.append({"pass": k, "pool": 0, "worker": 0, "start_s": r["submit"][k], "end_s": r["retire"][k],
                       "replica_id": 0, "entries": len(req[k]), "rows": len(req[k]), "seq": k, "step": None})
        for q in req[k]:
            rows.append({"pass": k, "copy": 0, "req_id": f"{q:08d}", "prefill": k < 2, "context_tokens": 128 + k // 2,
                         "num_tokens": 1, "num_output": 1, "outcome": "live"})
        for s in range(P):
            stages.append({"pass": k, "stage": s, "stages": P, "tau_s": taus[k][s],
                           "compute_start_s": r["c_start"][k, s], "compute_end_s": r["c_end"][k, s],
                           "hop_start_s": r["h_start"][k, s] if s < P - 1 else np.nan,
                           "hop_end_s": r["h_end"][k, s] if s < P - 1 else np.nan,
                           "wire_bytes": w(2) if s < P - 1 else None})
    ps, e, st = pd.DataFrame(passes), pd.DataFrame(rows), pd.DataFrame(stages)
    if perturb:
        perturb(ps, e, st)
    ends = e["pass"].map(ps.set_index("pass")["end_s"])
    n_out = e.groupby("req_id")["num_output"].sum()
    first = ends[e.num_output > 0].groupby(e["req_id"]).min()
    last = ends[e.num_output > 0].groupby(e["req_id"]).max()
    ids = [f"{q:08d}" for q in range(n_req)]
    rq = pd.DataFrame({"copy": 0, "req_id": ids, "release_s": 0.0, "buffer_s": np.float32(0.0),
                       "ttft_s": first.reindex(ids).to_numpy(np.float32), "e2e_s": last.reindex(ids).to_numpy(np.float32),
                       "delivered_tokens": n_out.reindex(ids).to_numpy()})
    d = tmp_path / "run"
    d.mkdir(exist_ok=True)
    if legacy:
        ps = ps.drop(columns="replica_id").rename(columns={"seq": "pp_seq", "step": "pp_step"})
    else:
        (d / "outputs.json").write_text(json.dumps({"schema": "outputs.v3", "roles": ["aggregated"]}))
    ps.to_parquet(d / PT.PASSES)
    e.to_parquet(d / PT.ENTRIES)
    st.to_parquet(d / ("pp_stages.parquet" if legacy else PT.STAGES))
    rq.to_parquet(d / "requests.parquet")
    (d / "run.toml").write_text('[engine]\nmodel = "m/llama-3.1-70b.toml"\n[engine.scheduler]\nmax_num_seqs = 256\n'
                                f'[candidate.aggregated]\npp = {P}\n')
    return d, T, hop


def _check(d, T, hop, P=2):
    run = PT.load_run(d)
    return PT.check(run, T, lambda t: [t / P] * P, hop, (0.0, 1.0))


def test_check_passes_a_rule_following_run(tmp_path):
    r = _check(*_run_dir(tmp_path))
    assert r["pass"], r
    assert r["times"]["submit"]["max_abs_s"] == 0.0 and r["wire_bytes"]["pass"] and r["requests"]["pass"]


def _fast_stage(ps, e, st):  # stage 1 of pass 10 really ran 0.5 ms shorter than its planned tau
    m = (st["pass"] == 10) & (st.stage == 1)
    st.loc[m, "compute_end_s"] = st.loc[m, "compute_end_s"] - 0.5 * ms


def _stall(ps, e, st):  # a scheduler stall: every pass from 20 on submitted 3 ms late
    ps.loc[ps["pass"] >= 20, "start_s"] = ps.loc[ps["pass"] >= 20, "start_s"] + 3 * ms


def _bytes(ps, e, st):  # wire bytes the model dimensions do not give
    m = (st["pass"] == 5) & (st.stage == 0)
    st.loc[m, "wire_bytes"] = st.loc[m, "wire_bytes"] * 2


@pytest.mark.parametrize("perturb,failed", [(_fast_stage, "compute_end"), (_stall, "submit"), (_bytes, "wire_bytes")])
def test_check_catches_timing_the_rules_do_not_give(tmp_path, perturb, failed):
    r = _check(*_run_dir(tmp_path, perturb=perturb))
    assert not r["pass"]
    if failed == "wire_bytes":
        assert not r["wire_bytes"]["pass"]
    else:
        assert not r["times"][failed]["pass"], r["times"]


def _swap_times(ps, e, st):  # two retirement times out of report order
    a, b = ps.loc[6, "end_s"], ps.loc[7, "end_s"]
    ps.loc[6, "end_s"], ps.loc[7, "end_s"] = b, a


def _swap_seq(ps, e, st):  # batch 7 retired before batch 6 (out of submission order)
    ps.loc[6, "seq"], ps.loc[7, "seq"] = 7, 6


@pytest.mark.parametrize("perturb,key", [(_swap_times, "retire_times_non_decreasing"),
                                         (_swap_seq, "retire_in_submission_order")])
def test_check_order(tmp_path, perturb, key):
    r = _check(*_run_dir(tmp_path, perturb=perturb))
    assert not r["order"][key] and not r["order"]["pass"] and not r["pass"]


def test_check_per_request_retirement(tmp_path):
    d, T, hop = _run_dir(tmp_path)
    rq = pd.read_parquet(d / "requests.parquet")
    rq.loc[0, "e2e_s"] = np.float32(rq.loc[0, "e2e_s"] + 1e-3)
    rq.to_parquet(d / "requests.parquet")
    r = _check(d, T, hop)
    assert not r["requests"]["completion"]["pass"] and not r["pass"]


def test_load_run_rejects_missing_tables_and_foreign_entries(tmp_path):
    with pytest.raises(FileNotFoundError, match="--passes"):
        PT.load_run(tmp_path)
    d, _, _ = _run_dir(tmp_path)
    rq = pd.read_parquet(d / "requests.parquet").iloc[1:]
    rq.to_parquet(d / "requests.parquet")
    with pytest.raises(ValueError, match="without a request row"):
        PT.load_run(d)


def test_load_run_reads_pre_v3_pass_tables(tmp_path):
    """Sweeps written before outputs.v3 name the stage table pp_stages and the columns pp_seq / pp_step."""
    (tmp_path / "new").mkdir()
    (tmp_path / "old").mkdir()
    new = PT.load_run(_run_dir(tmp_path / "new")[0])
    d, T, hop = _run_dir(tmp_path / "old", legacy=True)
    assert (d / "pp_stages.parquet").exists() and not (d / PT.STAGES).exists()
    old = PT.load_run(d)
    assert old["passes"]["seq"].tolist() == new["passes"]["seq"].tolist() == list(range(40))
    pd.testing.assert_frame_equal(old["stages"], new["stages"])
    assert _check(d, T, hop)["pass"]


def test_load_run_rejects_entries_not_matching_passes(tmp_path):
    d, _, _ = _run_dir(tmp_path)
    ps = pd.read_parquet(d / PT.PASSES)
    ps.loc[3, "entries"] = 3
    ps.to_parquet(d / PT.PASSES)
    with pytest.raises(ValueError, match="rows per pass"):
        PT.load_run(d)


def test_load_run_refuses_async_and_width_changes(tmp_path):
    """The replay is sync V1 with one fixed width: an async_v2 run or a re-formed (shrunk) replica is
    refused, not misreported."""
    d, _, _ = _run_dir(tmp_path)
    ps = pd.read_parquet(d / PT.PASSES)
    ps["step"] = pd.array(range(len(ps)), dtype="UInt64")
    ps.to_parquet(d / PT.PASSES)
    with pytest.raises(ValueError, match="async"):
        PT.load_run(d)
    (tmp_path / "w").mkdir()
    d, _, _ = _run_dir(tmp_path / "w")
    st = pd.read_parquet(d / PT.STAGES)
    st.loc[st["pass"] >= 20, "stages"] = 1
    st.to_parquet(d / PT.STAGES)
    with pytest.raises(ValueError, match="width changed"):
        PT.load_run(d)


def test_load_run_refuses_pd_and_role_scoped_async(tmp_path):
    """Review (r4): a shrunk async P/D run looks like P = 1 to the single-worker guard; the replay
    must refuse P/D runs and role-scoped async runners at entry."""
    d, _, _ = _run_dir(tmp_path)
    toml = (d / "run.toml").read_text()
    (d / "run.toml").write_text(toml + '[engine.prefill.scheduler.pipeline]\nrunner = "async_v2"\n')
    with pytest.raises(ValueError, match="P/D"):
        PT.load_run(d)
    (d / "run.toml").write_text(toml + '[engine.x.scheduler.pipeline]\nrunner = "async_v2"\n')
    with pytest.raises(ValueError, match="async"):
        PT.load_run(d)
    (d / "run.toml").write_text(toml)
    (d / "outputs.json").write_text('{"roles": ["prefill", "decode"]}')
    with pytest.raises(ValueError, match="aggregated runs only"):
        PT.load_run(d)


def test_load_run_refuses_single_stage_async_scheduling(tmp_path):
    """Review (ttft-async r2): `async_scheduling = true` sets no PP runner, so the runner guard
    misses it; the config key (any scheduler table) or the manifest's `scheduling.mode = "async"`
    refuses the run. `async_scheduling = false` is sync and replays."""
    d, _, _ = _run_dir(tmp_path)
    toml = (d / "run.toml").read_text()
    assert "[engine.scheduler]\n" in toml
    for text in (toml.replace("[engine.scheduler]\n", "[engine.scheduler]\nasync_scheduling = true\n"),
                 toml + "[engine.x.scheduler]\nasync_scheduling = true\n"):
        (d / "run.toml").write_text(text)
        with pytest.raises(ValueError, match="async scheduling"):
            PT.load_run(d)
    (d / "run.toml").write_text(toml + "[engine.x.scheduler]\nasync_scheduling = false\n")
    PT.load_run(d)
    (d / "run.toml").write_text(toml)
    (d / "manifest.json").write_text(json.dumps({"components": {"engine": [{"scheduling": {"mode": "async"}}]}}))
    with pytest.raises(ValueError, match="async scheduling"):
        PT.load_run(d)
    (d / "manifest.json").write_text(json.dumps({"components": {"engine": [{"hardware": "x"}]}}))
    PT.load_run(d)
