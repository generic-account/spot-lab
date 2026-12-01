import pytest

from tools.adapters.eviction import (SkyPilotTrace, convert_skypilot, convert_spotserve,
                                     load_spotserve)

TR = SkyPilotTrace([4, 4, 2, 2, 4, 0, 0, 1, 4], 300.0, 4)


def conv(sem, binning, **kw):
    return convert_skypilot(TR, source_pool="skypilot:p3.2xlarge|z", sim_pool="p3.2xlarge|z|spot",
                            semantics=sem, binning=binning, seed=0, **kw)


def test_counts_and_severity():
    ev, meta = conv("R1", "indep")
    assert len(ev) == 2 + 4
    assert all(e["severity"] == {"kind": "count", "value": 1} for e in ev)
    ev, _ = conv("R1", "cluster")
    assert sorted(e["severity"]["value"] for e in ev) == [2, 4]
    ev, _ = conv("R2", "indep")
    assert all(e["severity"] == {"kind": "fraction", "value": 0.25} for e in ev)
    ev, _ = conv("R2", "cluster")
    assert sorted(e["severity"]["value"] for e in ev) == [0.5, 1.0]
    assert meta["trace_stats"]["total_drop_nodes"] == 6


def test_times_in_bin_shifted_and_sorted():
    ev, meta = conv("R1", "indep")
    ts = [e["t_s"] for e in ev]
    assert ts == sorted(ts)
    assert [e["event_id"] for e in ev] == list(range(len(ev)))
    # drop at tick 2 -> kill in (300, 600]; drop at tick 5 -> kill in (1200, 1500]
    kills = sorted(t + 120.0 for t in ts)
    assert all(300 <= k <= 600 for k in kills[:2])
    assert all(1200 <= k <= 1500 for k in kills[2:])
    assert meta["time_shift_s"] == 120.0


def test_cluster_time_equals_first_indep_jitter():
    ind, _ = conv("R1", "indep")
    clu, _ = conv("R2", "cluster")
    assert set(e["t_s"] for e in clu) <= set(e["t_s"] for e in ind)


def test_clamp():
    tr = SkyPilotTrace([4, 3, 3], 300.0, 4)
    ev, meta = convert_skypilot(tr, source_pool="s", sim_pool="p", semantics="R1",
                                binning="indep", seed=0, nominal_lead_s=10_000.0)
    assert ev[0]["t_s"] == 0.0 and meta["clamped"] == 1


def test_below_target_unavailability():
    ev, _ = conv("R1", "cluster", unavailability="below_target")
    by_val = {e["severity"]["value"]: e for e in ev}
    # drop 4->2 at tick 2, recovered at tick 4 (t=1200)
    assert by_val[2]["unavailable_s"] == pytest.approx(1200 - (by_val[2]["t_s"] + 120))
    # drop 4->0 at tick 5, recovered at tick 8 (t=2400)
    assert by_val[4]["unavailable_s"] == pytest.approx(2400 - (by_val[4]["t_s"] + 120))
    ev, _ = conv("R1", "cluster")
    assert all(e["unavailable_s"] is None for e in ev)


def test_spotserve(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("0,add,a\n0,add,b\n60000,add,c\n120000,remove,a\n120000,remove,b\n"
                 "300000,add,d\n300000,remove,c\n360000,add,e\n")
    series = load_spotserve(str(p))
    assert series == [(0, 2), (60000, 3), (120000, 1), (300000, 1), (360000, 2)]
    ev, meta = convert_spotserve(series, source_pool="s", sim_pool="p", n_ours=6)
    assert meta["capacity_scale"] == 2.0 and meta["initial_capacity"] == 6
    assert [e["severity"]["value"] for e in ev] == [2, 4]
    # origin = end of ramp (60 s); kill at 60 s -> t_s = -60 -> clamped; next at 300-120
    assert ev[0]["t_s"] == 0.0 and ev[1]["t_s"] == pytest.approx(180.0)
    assert meta["clamped"] == 1
