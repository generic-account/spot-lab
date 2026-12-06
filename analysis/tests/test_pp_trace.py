"""Trace-driven saturated check (analysis/pp_trace.py): compaction, replay, check."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis import pp_ladder as L
from analysis import pp_trace as PT


def passes(taus, x, submits, retires, out_rows=1, rows=8):
    n = len(taus)
    return pd.DataFrame({
        "seq": range(n), "submit": submits, "retire": retires, "rows": [rows] * n, "n_prefill": [0] * n,
        "out_rows": [out_rows] * n, "stage_tau": [list(t) for t in taus],
        "h_start": [[0.0] * (len(t) - 1) for t in taus], "h_end": [[x] * (len(t) - 1) for t in taus],
    })


def test_replay_waits_for_sender_and_receiver():
    """Review counterexample: PP2, alternating passes of 2 ms and 1 ms per stage, 1 ms hops. The
    busiest-stage bound (2 + 1 compute + one 1 ms hop each = 5 ms) and the slowest dependency cycle
    (2 + 1 + 2 = 5 ms) both give 5 ms per round; the true round is 6 ms, because a hop starts only
    when the sender has computed and the receiver is free."""
    ms = 1e-3
    taus = [(2 * ms, 2 * ms), (1 * ms, 1 * ms)] * 4
    # Observed times = the hand-timed pipeline (Q = 2: pass i is formed when pass i - 2 retires).
    retire = [5, 7, 11, 13, 17, 19, 23, 25]
    submit = [0, 0, 5, 7, 11, 13, 17, 19]
    p = passes(taus, ms, [s * ms for s in submit], [r * ms for r in retire])
    r = PT.replay(p, taus, [ms] * len(taus))
    assert np.allclose(r["retire"], np.array(retire) * ms)
    assert np.allclose(np.diff(r["retire"][::2]), 6 * ms)


def test_replay_keeps_arrival_slack_and_first_submissions():
    ms = 1e-3
    taus = [(1 * ms, 1 * ms)] * 3
    # Pass 2 formed 3 ms after the latest retirement (pass 1's): an arrival, not a retirement, formed it.
    p = passes(taus, ms, [0, 0, 7 * ms], [3 * ms, 4 * ms, 10 * ms])
    r = PT.replay(p, taus, [ms] * 3)
    assert r["slack"][2] == pytest.approx(3 * ms) and r["trigger"][2] == 1
    assert r["submit"][2] == pytest.approx(r["retire"][1] + 3 * ms)


def test_check_flags_mispricing_and_rate():
    ms = 1e-3
    taus = [(1 * ms, 1 * ms)] * 40
    # equal passes, x = 0.5 ms: retire every 2.5 ms after the first
    r0 = PT.replay(passes(taus, 0.5 * ms, [0.0] * 40, [1e9] * 40), taus, [0.5 * ms] * 40)
    ret = list(r0["retire"])
    sub = [0.0, 0.0] + ret[:-2]
    p = passes(taus, 0.5 * ms, sub, ret)
    p["h_start"] = [[0.0]] * 40
    p["h_end"] = [[0.5 * ms]] * 40
    st = lambda T: [T / 2, T / 2]  # noqa: E731
    hop = lambda n: 0.5 * ms  # noqa: E731
    ok = PT.check(p, np.full(40, 2 * ms), st, hop, (0.0, 1.0))
    assert ok["pass"] and ok["rel_err"] == pytest.approx(0.0) and ok["pricing"]["max_rel"] == pytest.approx(0.0)
    bad = PT.check(p, np.full(40, 2.1 * ms), st, hop, (0.0, 1.0))
    assert not bad["pass"] and bad["pricing"]["max_rel"] == pytest.approx(0.05)
    assert bad["rel_err"] > 0.01  # the slower prediction: observed faster than predicted


def test_compact(tmp_path):
    lines = [
        {"kind": "meta", "pool": 0, "P": 2, "Q": 2, "budgets": {}, "kv": {}, "network": {}},
        {"kind": "batch", "pool": 0, "worker_id": 3, "seq": 0, "submit": 0.0, "tau": 0.01, "stage_tau": [0.01, 0.01],
         "entries": [["a", 1, 0, 128], ["b", 1, 64, 64]], "compute": [[0.0, 0.01], [0.011, 0.021]],
         "hops": [{"boundary": 0, "start": 0.01, "end": 0.011, "wire_bytes": 100}], "retire": 0.021},
        {"kind": "batch", "pool": 0, "worker_id": 3, "seq": 1, "submit": 0.021, "tau": 0.005, "stage_tau": [0.005, 0.005],
         "entries": [["a", 1, 128, 1], ["b", 1, 128, 1]], "compute": [[0.021, 0.026], [0.027, 0.032]],
         "hops": [{"boundary": 0, "start": 0.026, "end": 0.027, "wire_bytes": 2}], "retire": 0.032},
        {"kind": "request", "request_id": "a", "prompt": 128},
        {"kind": "request", "request_id": "b", "prompt": 128},
    ]
    t = tmp_path / "trace.jsonl"
    t.write_text("".join(json.dumps(x) + "\n" for x in lines))
    m = PT.compact(t, tmp_path / PT.PASSES)
    assert m["P"] == 2 and m["n_passes"] == 2
    d = pd.read_parquet(tmp_path / PT.PASSES)
    assert d.loc[0, ["n_prefill", "prefill_tokens", "prefill_kv", "n_decode", "out_rows"]].tolist() == [2, 192, 64, 0, 2]
    assert d.loc[1, ["n_prefill", "n_decode", "decode_ctx_sum", "out_rows", "rows"]].tolist() == [0, 2, 258, 2, 2]
    bad = [dict(lines[0]), dict(lines[1], retire=None)] + lines[3:]
    t.write_text("".join(json.dumps(x) + "\n" for x in bad))
    with pytest.raises(ValueError, match="dropped"):
        PT.compact(t, tmp_path / "x.parquet")


def test_strict_runs(tmp_path):
    with pytest.raises(FileNotFoundError):
        L._runs(tmp_path / "missing", strict=True)
