"""analysis.ablations: per-run extras, pairing, decision changes, and the CLI on synthetic arms
built from the frontier fixture (analysis/tests/frontier_synth.py)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from analysis import ablations as A
from analysis.tests import frontier_synth as F


def test_find_arms(tmp_path):
    for d in ("agg-full", "agg-instant", "pd-nocont", "pd-bogus", "other"):
        (tmp_path / d).mkdir()
    (tmp_path / "pd-full.txt").write_text("")
    arms = A.find_arms([tmp_path, None])
    assert set(arms) == {("agg", "full"), ("agg", "instant"), ("pd", "nocont")}


def test_nic_per_kill_counts_overlapping_windows_once():
    fl = pd.DataFrame({"t_lo": np.arange(0.0, 2000.0, 10.0)})
    fl["nic_s_handoff"], fl["nic_s_rec"], fl["nic_s_wl"] = 1.0, 0.0, 2.0
    one = A.nic_per_kill(fl, [1000.0])
    n = (A.NIC_WINDOW[1] - A.NIC_WINDOW[0]) / 10  # intervals in one window
    assert one["nic_handoff_per_kill"] == pytest.approx(n)
    assert one["nic_wl_per_kill"] == pytest.approx(2 * n)
    two = A.nic_per_kill(fl, [1000.0, 1010.0, 1000.0])  # duplicate kill time counted once
    assert two["nic_handoff_per_kill"] == pytest.approx((n + 1) / 2)
    assert np.isnan(A.nic_per_kill(fl, [])["nic_rec_per_kill"])


def test_outage_and_recovery():
    lo = np.arange(0.0, 100.0, 10.0)
    ro = pd.concat([pd.DataFrame({"t_lo": lo, "t_hi": lo + 10, "role": r, "in_window": lo >= 20,
                                  "replicas_serving": v}) for r, v in
                    (("prefill", [2] * 10), ("decode", [2, 2, 2, 1, 1, 2, 2, 0, 2, 2]))], ignore_index=True)
    assert A.outage_replica_s(ro) == pytest.approx(10 + 10 + 20)
    assert np.isnan(A.outage_replica_s(ro.drop(columns=["replicas_serving"])))
    inst = pd.DataFrame({"launched_s": [-3601.0, 500.0, 700.0, 900.0], "ready_s": [-3601.0, 700.0, 1000.0, None]})
    assert A.recovery_stats(inst) == pytest.approx(250.0)


def _P(rows):
    base = {"mode": "long_horizon", "hazard": 9.8, "shape": "s", "policy_label": "drain@notice", "level": "standard",
            "runs_dir": "", "kills": 1}
    return pd.DataFrame([dict(base, **r) for r in rows])


def test_paired_and_per_config():
    rows = []
    for rep in (0, 1):
        rows.append(dict(form="pd", variant="full", candidate_key="c", load=1.0, rep=rep, planner_key=f"f{rep}",
                         ttft_p90_s=2.0, tpot_p90_s=0.05, q=0.90, usd_per_mtok=11.0))
        rows.append(dict(form="pd", variant="nocont", candidate_key="c", load=1.0, rep=rep, planner_key=f"n{rep}",
                         ttft_p90_s=1.0, tpot_p90_s=0.05, q=0.95, usd_per_mtok=10.0, kills=0 if rep else 1))
    rows.append(dict(form="pd", variant="nocont", candidate_key="c", load=1.0, rep=2, planner_key="n2",
                     ttft_p90_s=1.0, tpot_p90_s=0.05, q=0.95, usd_per_mtok=10.0))  # unmatched
    D = A.paired(_P(rows), "contention")
    assert len(D) == 2
    assert D["d_ttft_p90_s"].tolist() == pytest.approx([100.0, 100.0])
    assert D["d_q"].tolist() == pytest.approx([-5.0, -5.0])
    assert D["d_usd_per_mtok"].tolist() == pytest.approx([10.0, 10.0])
    assert D["d_tpot_p90_s"].tolist() == pytest.approx([0.0, 0.0])
    C = A.per_config(D)
    assert len(C) == 1 and C["n_pairs"].iloc[0] == 2 and C["killed_share"].iloc[0] == 1.0
    assert A.paired(_P(rows), "lifecycle").empty


def test_decisions_flags_a_changed_pick_that_misses_the_slo():
    # two candidates, one load, two speeds; the ablated model thinks cheap "x" meets the SLO at both
    # speeds, the full model says it only meets the slow one -> at the fast speed the full model
    # picks "y" and the baseline pick misses the SLO.
    C = pd.DataFrame([
        dict(arm=a, candidate_key=k, load=1.0, usd_per_mtok=c, usd_per_mtok_lo=c, usd_per_mtok_hi=c, fleet="spot",
             shape=k, n_reps=1) for a in ("pd:full", "pd:nocont") for k, c in (("x", 5.0), ("y", 8.0))])
    QB = pd.DataFrame([dict(arm=a, candidate_key=k, load=1.0, speed=s, q=q) for a, k, s, q in [
        ("pd:full", "x", 10.0, 0.99), ("pd:full", "x", 50.0, 0.80), ("pd:full", "y", 10.0, 0.99),
        ("pd:full", "y", 50.0, 0.99), ("pd:nocont", "x", 10.0, 0.99), ("pd:nocont", "x", 50.0, 0.99),
        ("pd:nocont", "y", 10.0, 0.99), ("pd:nocont", "y", 50.0, 0.99)]])
    D = A.decisions(pd.DataFrame(), QB, C, "contention", "pd", 0.95).set_index("speed")
    assert not D.at[10.0, "changed"] and D.at[10.0, "full_pick"] == "x"
    assert D.at[50.0, "changed"] and D.at[50.0, "full_pick"] == "y" and D.at[50.0, "base_pick"] == "x"
    assert D.at[50.0, "base_misses_slo"] and D.at[50.0, "base_q_actual"] == pytest.approx(0.80)
    # an on-demand option enters both arms' choice sets
    C2 = pd.concat([C, pd.DataFrame([dict(arm="pd:on-demand", candidate_key="od", load=1.0, usd_per_mtok=6.0,
                                          usd_per_mtok_lo=6.0, usd_per_mtok_hi=6.0, fleet="on-demand", shape="od",
                                          n_reps=1)])], ignore_index=True)
    QB2 = pd.concat([QB, pd.DataFrame([dict(arm="pd:on-demand", candidate_key="od", load=1.0, speed=s, q=0.99)
                                       for s in (10.0, 50.0)])], ignore_index=True)
    D2 = A.decisions(pd.DataFrame(), QB2, C2, "contention", "pd", 0.95).set_index("speed")
    assert D2.at[50.0, "full_pick"] == "od" and D2.at[50.0, "base_pick"] == "x"
    assert D2.at[50.0, "regret_pct"] == pytest.approx(100 * (5.0 - 6.0) / 6.0)


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("abl")
    for d in ("agg-full", "agg-instant", "pd-full", "pd-nocont"):  # pd-*: same synthetic runs, named as P/D arms
        F.make(root / d)
    # the full model's killed runs (h >= 9.8) take twice the TTFT
    runs = root / "agg-full" / "runs"
    for line in (runs / "index.jsonl").read_text().splitlines():
        e = json.loads(line)
        if (e["meta"]["axes"].get("environment.h_per_instance_day") or 0) >= 9.8:
            p = runs / e["dir"] / "requests.parquet"
            t = pq.read_table(p)
            i = t.schema.get_field_index("ttft_s")
            pq.write_table(t.set_column(i, t.schema.field(i), pc.multiply(t["ttft_s"], pa.scalar(2.0, pa.float32()))), p)
    return root


def test_cli_end_to_end(roots, tmp_path):
    out = tmp_path / "figs"
    assert A.main(["--instant", str(roots), "--out", str(out), "--pd-note", "pre-router-fix, provisional"]) == 0
    for f in ("01_paired_deltas_lifecycle.png", "01_paired_deltas_lifecycle.csv", "02_eviction_nic.png",
              "03_decision_changes_agg_lifecycle.png", "03_decision_changes_agg_lifecycle.csv", "SUMMARY.md",
              "summary.json", "pairs.csv", "runs.csv"):
        assert (out / f).exists(), f
    all_pairs = pd.read_csv(out / "pairs.csv")
    assert set(all_pairs["hazard"]) == {9.8}
    pairs = all_pairs[all_pairs["effect"] == "lifecycle"]
    assert len(pairs) == 4  # 2 spot shapes x 2 loads at h 9.8, rep 0
    assert pairs["d_ttft_p90_s"].tolist() == pytest.approx([100.0] * 4)
    assert pairs["d_usd_per_mtok"].abs().max() == pytest.approx(0.0)
    assert pairs["killed"].all()
    cont = all_pairs[all_pairs["effect"] == "contention"]
    assert len(cont) == 4 and cont["d_ttft_p90_s"].abs().max() == pytest.approx(0.0)  # identical arms
    ev = pd.read_csv(out / "02_eviction_nic.csv")
    assert set(ev["arm"]) == {"contention (full model)", "no contention"}
    assert (ev["t_lo"] - F.KILL_T).between(-300, 900).all()
    # each panel reads its own arm's run (planner keys repeat across the synthetic arms)
    src = dict(zip(ev["arm"], ev["runs_dir"].map(lambda p: p.rstrip("/").split("/")[-2])))
    assert src == {"contention (full model)": "pd-full", "no contention": "pd-nocont"}
    S = json.loads((out / "summary.json").read_text())
    e = S["effects"]["lifecycle"]["agg"]
    assert e["pairs_with_kill"] == 4 and e["ttft_p90_s_killed_median"] == pytest.approx(100.0)
    # the default arm's all-on-demand configs join the decision space of both arms
    D = pd.read_csv(out / "03_decision_changes_agg_lifecycle.csv")
    assert len(D) and not D["changed"].any()
    md = (out / "SUMMARY.md").read_text()
    assert "Replacement startup" in md and "NIC contention" in md
    assert "**Prefill/decode (pre-router-fix, provisional)**" in md and "| pd:full (pre-router-fix" in md
    assert "**Aggregated**" in md and "| agg:full |" in md  # aggregated rows stay unlabelled
    # nic per kill over the synthetic weight load: 6 intervals x 5 NIC-s each
    runs = pd.read_csv(out / "runs.csv")
    k = runs[(runs["mode"] == "long_horizon")]
    assert k["nic_wl_per_kill"].tolist() == pytest.approx([30.0] * len(k))


def test_no_pairs_is_an_error(tmp_path):
    F.make(tmp_path / "agg-full")
    with pytest.raises(SystemExit):
        A.run([tmp_path], tmp_path / "out")
