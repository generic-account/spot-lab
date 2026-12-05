"""Pareto utilities, histogram quantiles, regret/CVaR plumbing into the figures, recovery
timelines, TTFT-overhead sensitivity and graceful degradation of the figure pipeline."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import estimators as E
from analysis import hist as H
from analysis import ledger as Lg
from analysis import pareto as P
from analysis import recovery as R
from analysis import sensitivity as Sx
from analysis.figures import compute as C
from analysis.figures import figs as F
from analysis.figures.context import Context, enrich
from analysis.stats import cvar

SLO = "interactive"


# ------------------------------------------------------------------ Pareto
def test_nondominated_known_2d_front():
    pts = np.array([[1, 9], [2, 7], [3, 8], [4, 4], [5, 5], [6, 1], [7, 1]], float)
    m = P.nondominated(pts, ["min", "min"])
    assert m.tolist() == [True, True, False, True, False, True, False]


def test_nondominated_3d_mixed_sense_and_nan():
    # (cost min, latency min, Q max)
    pts = np.array([[1, 5, 0.90], [2, 1, 0.90], [2, 5, 0.90], [3, 3, 0.99], [1, 5, 0.80], [np.nan, 1, 1.0], [4, 4, 0.995]])
    assert P.nondominated(pts, ["min", "min", "max"]).tolist() == [True, True, False, True, False, False, True]


def test_nondominated_constraints_exclude_and_cannot_dominate():
    pts = np.array([[1, 1], [2, 2], [3, 0.5]], float)
    feas = np.array([False, True, True])
    # the infeasible point (1, 1) would dominate (2, 2); excluded, it cannot
    assert P.nondominated(pts, ["min", "min"], feas).tolist() == [False, True, True]


def test_nondominated_eps_ties_and_duplicates_and_inf():
    pts = np.array([[1.0, 1.0], [1.0, 1.0], [1.005, 1.0], [np.inf, 0.5]])
    assert P.nondominated(pts, ["min", "min"]).tolist() == [True, True, False, True]
    assert P.nondominated(pts, ["min", "min"], eps=0.01).tolist() == [True, True, True, True]
    # +inf latency on a min objective can only be dominated
    assert P.nondominated(np.array([[1.0, np.inf], [1.0, 2.0]]), ["min", "min"]).tolist() == [False, True]


def test_front_with_constraints_and_staircase():
    t = pd.DataFrame({"J": [1.0, 2.0, 3.0, 0.5], "lat": [3.0, 2.0, 1.0, 0.1], "Q": [0.99, 0.995, 0.999, 0.5]})
    f = P.front(t, {"J": "min", "lat": "min", "Q": "max"}, {"Q": (">=", 0.99)})
    assert f["feasible"].tolist() == [True, True, True, False]
    assert f["pareto"].tolist() == [True, True, True, False]
    xs, ys = P.staircase([3, 1, 2], [1, 3, 2])
    assert xs.tolist() == [1, 2, 2, 3, 3] and ys.tolist() == [3, 3, 2, 2, 1]


def _hist_rows(cands_lat_q):
    rows = []
    for c, (cost, lat, q, lat2) in cands_lat_q.items():
        n = 1000
        rows.append({"cand": c, "cost": cost, "n_counted": n, f"n_slo__{SLO}": int(q * n), "n_slo__relaxed": n,
                     "bill_refunded": 0.0, "hist_ttft": json.dumps(H.from_samples([lat] * 100)),
                     "hist_e2e": json.dumps(H.from_samples([lat2] * 100))})
    return pd.DataFrame(rows)


def test_front_family_per_requirement():
    df = _hist_rows({"a": (100.0, 1.0, 0.999, 10.0), "b": (80.0, 3.0, 0.995, 5.0), "c": (60.0, 0.5, 0.9, 1.0)})
    pooled = P.pooled_rows(df, "cand", latency=(("ttft", 0.99), ("e2e", 0.99)))
    assert pooled.set_index("cand").loc["c", f"Q__{SLO}"] == pytest.approx(0.9)
    fam = P.front_family(pooled, [P.Requirement(SLO, 0.99, "ttft_p99"), P.Requirement("relaxed", 0.99, "ttft_p99"),
                                  P.Requirement(SLO, 0.99, "e2e_p99"), P.Requirement(SLO, 0.99, "ttft_p99", latency_max=2.0)])
    by = {r: set(g.loc[g["pareto"], "cand"]) for r, g in fam.groupby("requirement")}
    assert by[f"L={SLO}, Q≥0.99, ttft_p99"] == {"a", "b"}            # c infeasible under L=interactive
    assert by["L=relaxed, Q≥0.99, ttft_p99"] == {"c"}                 # c dominates under relaxed (cheapest, fastest)
    assert by[f"L={SLO}, Q≥0.99, e2e_p99"] == {"a", "b"}
    assert by[f"L={SLO}, Q≥0.99, ttft_p99, ttft_p99≤2s"] == {"a"}     # latency cap removes b


# ------------------------------------------------------------------ histograms
def test_hist_quantiles_from_merged_histograms():
    rng = np.random.default_rng(0)
    xs = rng.lognormal(0.0, 1.0, 20000)
    h1, h2 = H.from_samples(xs[:7000]), H.from_samples(xs[7000:])
    m = H.merge([h1, h2])
    width = 2 ** (1 / 8)  # bucket ratio
    for q in (0.5, 0.9, 0.99):
        assert H.quantile(m, q) / np.quantile(xs, q) == pytest.approx(1.0, abs=width - 1)
    # merged quantile ≠ mean of per-run quantiles in general; merged equals the pooled sample's
    assert H.quantile(m, 0.99) == pytest.approx(H.quantile(H.from_samples(xs), 0.99))
    assert math.isinf(H.quantile(H.from_samples([1.0, 2e4]), 0.99))  # overflow tail never looks fast


def test_hist_mass_between_used_by_overhead_shift():
    h = H.from_samples([1.0] * 50 + [3.0] * 50)
    assert Sx._mass_between(h, 0.5, 10.0) == pytest.approx(100.0)
    assert Sx._mass_between(h, 2.0, 10.0) == pytest.approx(50.0)
    assert Sx._mass_between(h, 10.0, 2.0) == 0.0


# ------------------------------------------------------------------ CVaR
def test_cvar_keeps_zero_slo_days_as_inf():
    rows = pd.DataFrame({"rep": [0, 1], "daily": [
        json.dumps([{"day": 0, "partial": False, "cost": 100.0, "n_counted": 10, "n_slo": {SLO: 100}},
                    {"day": 1, "partial": False, "cost": 100.0, "n_counted": 10, "n_slo": {SLO: 0}}]),
        json.dumps([{"day": 0, "partial": False, "cost": 100.0, "n_counted": 10, "n_slo": {SLO: 50}},
                    {"day": 1, "partial": False, "cost": 0.0, "n_counted": 0, "n_slo": {SLO: 0}}])]})
    blocks = E.daily_blocks(rows, SLO)
    assert sorted(v for _, v in blocks) == [1.0, 2.0, math.inf]  # empty day (no cost, no units) skipped
    assert math.isinf(cvar([v for _, v in blocks], 0.9))
    assert cvar([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(3.5)
    est = E.cvar90(rows, SLO, resamples=50)
    assert math.isinf(est.value)


# ------------------------------------------------------------------ synthetic planner ledger
def _row(cand, rep, mode, cost, n_slo, cell, h, ff_cell=None, n_sel=10, policy="drain", spot=1.0, ttft=0.5, daily=None, **kw):
    n = 1000
    r = {"status": "ok", "mode": mode, "rep": rep, "split": "selection" if rep < n_sel else "heldout",
         "meta_candidate_key": cand, "meta_cell": cell, "meta_ff_cell": ff_cell, "cost": cost, f"n_slo__{SLO}": n_slo,
         "n_counted": n, "completed_tokens": n * 100, "offered_tokens": n * 100, "provider_losses": 40.0 if mode != "failure_free" else 0.0,
         "meta_regime_cycles": 25.0, "bill_refunded": 0.02 * cost, "bill_serving": 1.02 * cost, "bill_total": cost,
         "completed_units": n, "t_warm_s": 0.0, "t_end_s": 86400.0, "policy": policy, "replace_at": "kill",
         "aggregated_spot_fraction": spot, "aggregated_replicas": 4, "aggregated_standby": 0,
         "axis_environment.h_per_instance_day": h, "axis_lifecycle.boot_s": 120.0, "process_name": "regime" if h else "none",
         "measured_frac": 0.9, "experiment": "x", "timing_model": "aisim",
         "daily": json.dumps(daily or [{"day": 0, "partial": False, "cost": cost, "n_counted": n, "n_slo": {SLO: n_slo}}])}
    for m in ("ttft", "tpot", "max_gap", "e2e"):
        r[f"hist_{m}"] = json.dumps(H.from_samples([ttft] * 10))
    r.update(kw)
    return r


def _sweep(n_sel=10, n_ho=10, seed=0):
    """Candidates a (cheap failure-free, fragile) and b (robust); od = all on-demand. Two hazards."""
    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(n_sel + n_ho):
        for c, base, spot in (("a", 100.0, 1.0), ("b", 110.0, 1.0), ("od", 250.0, 0.0)):
            rows.append(_row(c, rep, "failure_free", base * (1 + 0.01 * rng.normal()), 1000, "FF", 0.0, spot=spot, n_sel=n_sel,
                             policy="drain" if c != "b" else "replay"))
        for cell, h, fail in (("E1", 1.0, {"a": 105.0, "b": 112.0}), ("E10", 10.0, {"a": 160.0, "b": 125.0})):
            for c, cost in fail.items():
                rows.append(_row(c, rep, "long_horizon", cost * (1 + 0.01 * rng.normal()), 995, cell, h, ff_cell="FF",
                                 n_sel=n_sel, policy="drain" if c == "a" else "replay", ttft=0.4 if c == "a" else 0.8))
    return pd.DataFrame(rows)


def _ctx(df, q_min=0.99, **kw):
    return Context(df=enrich(df), slo=SLO, q_min=q_min, sources=[], resamples=200, **kw)


def test_regret_plumbing_into_tables_and_figure(tmp_path):
    ctx = _ctx(_sweep())
    reg, notes = C.regret(ctx)
    r = reg.set_index("cell")
    assert (r.loc["E10", "c_A"], r.loc["E10", "c_F"]) == ("a", "b")
    assert r.loc["E10", "regret_value"] == pytest.approx(160 / 995 - 125 / 995, rel=0.05)
    assert r.loc["E10", "regret_lo"] > 0
    assert r.loc["E1", "regret_value"] == 0.0  # same choice at low hazard
    assert set(r["hazard"]) == {1.0, 10.0}
    prov = F.f2(ctx, tmp_path)
    assert prov["panels"]["a"]["status"] == "ok" and prov["panels"]["b"]["status"] == "ok"
    assert prov["panels"]["c"]["status"] == "insufficient"  # no burstiness axis in the synthetic ledger
    assert prov["panels"]["e"]["c_A"] == ["a"] and prov["panels"]["e"]["c_F"] == ["b"]  # tied sets
    side = json.loads((tmp_path / "f2_regret_pareto.json").read_text())
    assert side["slo"] == SLO and side["q_min"] == 0.99 and "git_sha" in side and "ledger_sha256" in side
    assert (tmp_path / "f2_regret_pareto.pdf").exists() and (tmp_path / "f2_regret_pareto.png").exists()


def test_f1_direct_points_usable_and_ondemand(tmp_path):
    ctx = _ctx(_sweep())
    d, split = C.direct(ctx)
    assert split == "heldout" and d["usable"].all()
    assert set(d["estimator"]) == {"direct"}
    a10 = d[(d.cand == "a") & (d.cell == "E10")].iloc[0]
    assert a10["refunded_share"] == pytest.approx(0.02 / 1.02, rel=1e-6)
    assert a10["J_gross"] > a10["J"]
    prov = F.f1(ctx, tmp_path)
    assert prov["status"] == "ok" and prov["panels"]["slice0"]["n_direct"] == 4
    assert prov["envelope_rule"] == "selection_chosen_heldout_evaluated"
    assert prov["seeds"]["selection_reps"] == list(range(10))
    assert prov["seeds"]["heldout_reps"] == list(range(10, 20))


def test_f1_plots_exact_f1_envelope_selection_heldout(tmp_path, monkeypatch):
    """F1 must plot the exact rows of E.f1_envelope (selection-chosen, held-out-evaluated),
    including held-out CIs, Q, refunded-share shading, mixed-spot class grouping, infeasible
    exclusion, and the all-on-demand reference line."""
    from matplotlib.collections import LineCollection, PolyCollection
    from analysis.figures import style as S

    rows = []
    n_sel, n_ho = 4, 4
    # Deterministic per-rep jitter so delta-t CIs are finite and non-zero.
    jitter = [-2.0, -1.0, 1.0, 2.0]

    def add(cand, rep, mode, cost, n_slo, cell, h, *, ff_cell=None, policy="drain", spot=1.0, refund_frac=0.05):
        split = "selection" if rep < n_sel else "heldout"
        j = jitter[rep % 4]
        c = cost + j
        rows.append(_row(
            cand, rep, mode, c, n_slo, cell, h, ff_cell=ff_cell, n_sel=n_sel, policy=policy, spot=spot,
            bill_refunded=refund_frac * c, bill_serving=(1.0 + refund_frac) * c, bill_total=c,
            rep_seed=f"seed-{rep}",
        ))

    for rep in range(n_sel + n_ho):
        is_sel = rep < n_sel
        # All-on-demand candidates (failure-free):
        # od_a wins on selection (200 < 220), loses on held-out (210 > 190).
        # Envelope must pick od_a and evaluate it on held-out (~210/1000 = 0.210).
        add("od_a", rep, "failure_free", 200.0 if is_sel else 210.0, 1000, "FF", 0.0, spot=0.0, refund_frac=0.0)
        add("od_b", rep, "failure_free", 220.0 if is_sel else 190.0, 1000, "FF", 0.0, spot=0.0, refund_frac=0.0)

        for cell, h, a_sel, a_ho, b_sel, b_ho, m50_sel, m50_ho, m25_sel, m25_ho in (
            ("E1", 1.0, 105.0, 112.0, 115.0, 100.0, 130.0, 136.0, 140.0, 125.0),
            ("E10", 10.0, 130.0, 170.0, 150.0, 120.0, 145.0, 155.0, 160.0, 140.0),
        ):
            # All-spot drain@kill: spot_a wins on selection, loses on held-out (winner's-curse trap).
            add("spot_a", rep, "long_horizon", a_sel if is_sel else a_ho, 995, cell, h,
                ff_cell="FF", policy="drain", spot=1.0, refund_frac=0.05)
            add("spot_b", rep, "long_horizon", b_sel if is_sel else b_ho, 995, cell, h,
                ff_cell="FF", policy="drain", spot=1.0, refund_frac=0.01)
            # Mixed-spot drain@kill: two different fractional spot ratios (0.50 and 0.25) belong to
            # one E.f1_envelope class ("mixed"); mix_50 wins on selection, loses on held-out.
            add("mix_50", rep, "long_horizon", m50_sel if is_sel else m50_ho, 996, cell, h,
                ff_cell="FF", policy="drain", spot=0.50, refund_frac=0.03)
            add("mix_25", rep, "long_horizon", m25_sel if is_sel else m25_ho, 996, cell, h,
                ff_cell="FF", policy="drain", spot=0.25, refund_frac=0.02)
            # Infeasible replay@kill: fails q_min on selection (Q=0.90), passes on held-out (Q=0.995).
            add("bad_rep", rep, "long_horizon", 90.0, 900 if is_sel else 995, cell, h,
                ff_cell="FF", policy="replay", spot=1.0, refund_frac=0.02)

    df = pd.DataFrame(rows)
    expected = E.f1_envelope(df, SLO, 0.99)

    # Sanity-check our synthetic trap actually exercises selection-chosen != heldout-min.
    exp_lh = expected[expected["mode"] == "long_horizon"].set_index(["cell", "spot_class", "standby_n", "policy_label"])
    assert exp_lh.loc[("E10", "1", 0, "drain@kill"), "chosen"] == "spot_a"
    assert exp_lh.loc[("E10", "mixed", 0, "drain@kill"), "chosen"] == "mix_50"
    assert not bool(exp_lh.loc[("E10", "1", 0, "replay@kill"), "feasible"])
    exp_od = expected[expected["policy_label"] == "all_on_demand"].iloc[0]
    assert exp_od["chosen"] == "od_a" and exp_od["J"] == pytest.approx(210.0 / 1000.0)
    assert exp_od["J_sel"] == pytest.approx(200.0 / 1000.0)

    # Capture matplotlib Figure before S.save closes it so we assert on the actual plotted artists.
    captured = {}
    orig_save = S.save

    def spy_save(fig, out_dir, name):
        ax, axq = fig.axes[0], fig.axes[1]
        curves = {}
        od_line_y = None
        for ln in ax.lines:
            lab = ln.get_label()
            if lab == "all on-demand (failure-free)":
                od_line_y = float(ln.get_ydata()[0])
            elif lab and not lab.startswith("_"):
                curves[lab] = (np.asarray(ln.get_xdata(), float).tolist(), np.asarray(ln.get_ydata(), float).tolist())
        # Errorbar vertical segments: each LineCollection on ax corresponds to one errorbar call.
        err_bars = []
        for col in ax.collections:
            if isinstance(col, LineCollection):
                for seg in col.get_segments():
                    err_bars.append((float(seg[0][0]), float(seg[0][1]), float(seg[1][1])))
        # Refunded-share fill_between PolyCollections (exclude the neutral axhspan CI band).
        polys = [col.get_paths()[0].vertices for col in ax.collections if isinstance(col, PolyCollection)]
        q_curves = [
            (np.asarray(ln.get_xdata(), float).tolist(), np.asarray(ln.get_ydata(), float).tolist())
            for ln in axq.lines if len(ln.get_xdata()) == 2 and not (ln.get_ydata()[0] == ln.get_ydata()[1] == 0.99)
        ]
        captured.update(curves=curves, od_line_y=od_line_y, err_bars=err_bars, polys=polys, q_curves=q_curves)
        return orig_save(fig, out_dir, name)

    monkeypatch.setattr(S, "save", spy_save)

    ctx = _ctx(df, ttft_overheads=[0.0])
    prov = F.f1(ctx, tmp_path)

    # 1. Plotted curve (hazard, J) coordinates match E.f1_envelope's feasible long-horizon rows exactly.
    h_map = {"E1": 1.0, "E10": 10.0}
    exp_feas = expected[(expected["mode"] == "long_horizon") & expected["feasible"]].copy()
    exp_feas["hazard"] = exp_feas["cell"].map(h_map)
    exp_feas["fam"] = [
        C.envelope_family_label(sc, int(sb), pl)
        for sc, sb, pl in zip(exp_feas["spot_class"], exp_feas["standby_n"], exp_feas["policy_label"])
    ]
    assert set(captured["curves"]) == set(exp_feas["fam"])
    for fam, g in exp_feas.groupby("fam", sort=True):
        g = g.sort_values("hazard")
        xs, ys = captured["curves"][fam]
        assert xs == pytest.approx(g["hazard"].tolist())
        assert ys == pytest.approx(g["J"].tolist())

    # 2. Plotted CI error bars match E.f1_envelope's [J_lo, J_hi] exactly.
    assert len(captured["err_bars"]) == len(exp_feas)
    got_bars = sorted(captured["err_bars"], key=lambda t: (t[0], t[1]))
    want_bars = sorted(
        [(float(r["hazard"]), float(r["J_lo"]), float(r["J_hi"])) for _, r in exp_feas.iterrows()],
        key=lambda t: (t[0], t[1]),
    )
    for (gx, glo, ghi), (wx, wlo, whi) in zip(got_bars, want_bars):
        assert gx == pytest.approx(wx)
        assert glo == pytest.approx(wlo)
        assert ghi == pytest.approx(whi)

    # 3. Plotted all-on-demand horizontal line matches E.f1_envelope's all_on_demand held-out J.
    assert captured["od_line_y"] == pytest.approx(float(exp_od["J"]))

    # 4. Refunded-share shading spans [J, J_gross] for each plotted curve (2 curves + 1 axhspan = 3 polys).
    assert len(captured["polys"]) >= 2
    # Check that each curve's J_gross (1.05*J for spot_a, 1.03*J for mix_50) appears in fill_between vertices.
    all_poly_y = np.concatenate([v[:, 1] for v in captured["polys"]])
    for _, r in exp_feas.iterrows():
        rf = 0.05 if r["chosen"] == "spot_a" else 0.03
        want_gross = float(r["J"]) * (1.0 + rf)
        assert np.min(np.abs(all_poly_y - want_gross)) < 1e-9

    # 5. Plotted Q curves on axq match E.f1_envelope's held-out Q values.
    assert len(captured["q_curves"]) == 2
    got_q = sorted(captured["q_curves"], key=lambda t: t[1][0])
    want_q = sorted(
        [(g.sort_values("hazard")["hazard"].tolist(), g.sort_values("hazard")["Q"].tolist())
         for _, g in exp_feas.groupby("fam", sort=True)],
        key=lambda t: t[1][0],
    )
    for (gx, gq), (wx, wq) in zip(got_q, want_q):
        assert gx == pytest.approx(wx) and gq == pytest.approx(wq)

    # 6. Provenance JSON records the envelope rule, seeds, points, and all-on-demand reference.
    side = json.loads((tmp_path / "f1_breakeven.json").read_text())
    assert side["estimator"] == "f1_envelope"
    assert side["envelope_rule"] == "selection_chosen_heldout_evaluated"
    assert side["selection_split"] == "selection" and side["evaluation_split"] == "heldout"
    assert side["seeds"]["selection_reps"] == [0, 1, 2, 3]
    assert side["seeds"]["heldout_reps"] == [4, 5, 6, 7]
    assert side["seeds"]["selection_seeds"] == [f"seed-{i}" for i in range(4)]
    assert side["seeds"]["heldout_seeds"] == [f"seed-{i}" for i in range(4, 8)]
    p0 = side["panels"]["slice0"]
    assert p0["n_direct"] == len(exp_feas) == 4
    assert p0["n_infeasible"] == 2
    assert p0["all_on_demand"]["chosen"] == "od_a"
    assert p0["all_on_demand"]["J"] == pytest.approx(float(exp_od["J"]))
    assert p0["all_on_demand"]["J_sel"] == pytest.approx(float(exp_od["J_sel"]))
    pts_by_key = {(p["cell"], p["spot_class"], p["standby_n"], p["policy_label"]): p for p in p0["points"]}
    assert set(pts_by_key) == {
        (r["cell"], r["spot_class"], int(r["standby_n"]), r["policy_label"]) for _, r in exp_feas.iterrows()
    }
    for key, p in pts_by_key.items():
        er = exp_lh.loc[key]
        assert p["chosen"] == er["chosen"]
        assert p["J"] == pytest.approx(float(er["J"]))
        assert p["J_lo"] == pytest.approx(float(er["J_lo"]))
        assert p["J_hi"] == pytest.approx(float(er["J_hi"]))
        assert p["Q"] == pytest.approx(float(er["Q"]))
        assert p["J_sel"] == pytest.approx(float(er["J_sel"]))


def test_f1_insufficient_without_heldout_reps(tmp_path):
    """Selection-only ledgers cannot satisfy the selection/held-out envelope rule: F1 degrades
    to an insufficient-data panel rather than evaluating on selection reps."""
    df = _sweep(n_sel=4, n_ho=0)
    prov = F.f1(_ctx(df), tmp_path)
    assert prov["status"] == "insufficient"
    assert prov["envelope_rule"] == "selection_chosen_heldout_evaluated"
    assert prov["seeds"]["selection_reps"] == [0, 1, 2, 3]
    assert prov["seeds"]["heldout_reps"] == []
    assert "held-out" in prov["panels"]["a"]["note"]


def test_cvar_in_report_tables(tmp_path):
    from analysis import mdreport

    df = _sweep(n_sel=2, n_ho=2)
    bad = (df.meta_candidate_key == "a") & (df["mode"] == "long_horizon") & (df.rep == 3)
    df.loc[bad, "daily"] = json.dumps([{"day": 0, "partial": False, "cost": 50.0, "n_counted": 10, "n_slo": {SLO: 0}},
                                       {"day": 1, "partial": False, "cost": 50.0, "n_counted": 10, "n_slo": {SLO: 10}}])
    p = mdreport.write(_ctx(df), tmp_path)
    cv = pd.read_csv(tmp_path / "tables" / "cvar.csv")
    a = cv[(cv.cand == "a") & (cv.cell == "E10")].iloc[0]
    assert math.isinf(a["cvar90"])
    assert "CVaR" in p.read_text()


# ------------------------------------------------------------------ graceful degradation
def test_all_figures_degrade_on_empty_and_failure_free_only(tmp_path):
    for name, df in (("empty", pd.DataFrame({"status": pd.Series(dtype=str)})),
                     ("ff", _sweep(2, 2).query("mode == 'failure_free'"))):
        ctx = _ctx(df.reset_index(drop=True), data_root=tmp_path / "nodata")
        res = F.run(ctx, tmp_path / name)
        assert set(res) == {"F1", "F2", "F3", "F4", "F5", "F6", "F7"}
        for k, prov in res.items():
            assert "error" not in prov, (name, k, prov.get("error"))
            assert prov["status"] in ("ok", "partial", "insufficient")
            for f in prov["files"]:
                assert (tmp_path / name / f).exists()
        assert res["F7"]["status"] == "insufficient"
        assert res["F2"]["panels"]["a"]["status"] == "insufficient"


def test_f7_insufficient_robustness_is_not_a_verdict(tmp_path, monkeypatch):
    """robust = None (status insufficient) must render an insufficient panel, not "NOT robust";
    a robust cell with a not-estimable (None) agreement row still renders."""
    nan = float("nan")
    rob = pd.DataFrame([
        dict(headline_cell="H0", alternative="(baseline)", cell="H0", c_A="a", c_F="b", regret=0.1,
             regret_lo=nan, regret_hi=nan, decision_agrees=True, sign_agrees=True, robust=None,
             status="insufficient", note="no robustness alternatives with failure runs"),
        dict(headline_cell="H1", alternative="(baseline)", cell="H1", c_A="a", c_F="b", regret=0.1,
             regret_lo=0.0, regret_hi=0.2, decision_agrees=True, sign_agrees=True, robust=True,
             status="ok", note=""),
        dict(headline_cell="H1", alternative="victim=count", cell="H1a", c_A="a", c_F="b", regret=0.2,
             regret_lo=0.1, regret_hi=0.3, decision_agrees=None, sign_agrees=True, robust=True,
             status="ok", note=""),
    ])
    monkeypatch.setattr(C, "robustness", lambda ctx: rob)
    ctx = _ctx(_sweep(2, 2), data_root=tmp_path / "nodata")
    prov = F.f7(ctx, tmp_path / "f7")
    assert prov["panels"]["a"]["status"] == "insufficient"
    assert "no robustness alternatives" in prov["panels"]["a"]["note"]
    assert prov["panels"]["b"]["status"] == "ok" and "robust=True" in prov["panels"]["b"]["note"]


def test_figure_exception_becomes_insufficient_panel(tmp_path, monkeypatch):
    def boom(ctx, out):
        raise RuntimeError("synthetic failure")

    monkeypatch.setitem(F.FIGURES, "F3", boom)
    res = F.run(_ctx(_sweep(2, 2)), tmp_path, ["F3"])
    assert res["F3"]["status"] == "insufficient" and "synthetic failure" in res["F3"]["error"]


def test_benchmarks_schema(tmp_path):
    d = tmp_path / "validation" / "benchmarks"
    d.mkdir(parents=True)
    (d / "results.json").write_text(json.dumps({"points": [
        {"id": "x:out_tok_s", "metric": "out_tok_s", "published": 100.0, "simulated_spotlab": 110.0, "simulated_aisim": 108.0,
         "class": ["engine", "precision"], "uncertain": False},
        {"id": "y:ttft_mean_ms", "metric": "ttft_mean_ms", "published": 50.0, "simulated_spotlab": 25.0, "simulated_aisim": None,
         "class": ["config"]}]}))
    b, note = C.benchmarks(tmp_path)
    assert len(b) == 3 and set(b["engine"]) == {"SpotLab", "AISim"}
    s = b[b.engine == "SpotLab"].set_index("metric")
    assert s.loc["out_tok_s", "rel_err_pct"] == pytest.approx(10.0)
    assert s.loc["ttft_mean_ms", "metric_group"] == "TTFT" and s.loc["out_tok_s", "class"] == "engine+precision"
    assert "2 published metric points" in note
    b2, note2 = C.benchmarks(tmp_path / "missing")
    assert not len(b2) and "no benchmark files" in note2


# ------------------------------------------------------------------ recovery
def test_recovery_chain_and_promotion():
    inst = [
        # victim 0 killed at 1000 (noticed 880): a standby promoted at 890 restores its capacity
        {"id": 0, "standby": False, "ready_s": 0.0, "end_kind": "provider_kill", "ended_s": 1000.0, "noticed_s": 880.0, "pool": "p"},
        {"id": 5, "standby": True, "ready_s": 0.0, "promoted_s": 890.0, "end_kind": "censored", "ended_s": None},
        # victim 1 killed at 1000 (noticed 900, after the promotion): replacement 2 is killed while loading,
        # its own replacement 3 is ready at 1500
        {"id": 1, "standby": False, "ready_s": 0.0, "end_kind": "provider_kill", "ended_s": 1000.0, "noticed_s": 900.0, "pool": "p"},
        {"id": 2, "standby": False, "cause_instance": 1, "ready_s": None, "end_kind": "provider_kill", "ended_s": 1100.0,
         "noticed_s": 1050.0, "pool": "p"},
        {"id": 3, "standby": False, "cause_instance": 2, "ready_s": 1500.0, "end_kind": "censored", "ended_s": None},
        # a never-promoted standby killed: no serving capacity lost
        {"id": 6, "standby": True, "ready_s": 0.0, "end_kind": "provider_kill", "ended_s": 3000.0, "noticed_s": 2880.0, "pool": "p"},
    ]
    cl = R.clusters_from_instances(inst)
    c0 = cl[0]
    assert c0["k"] == 2 and c0["k_serving"] == 2
    v = {x["id"]: x for x in c0["victims"]}
    assert v[0]["kill_to_ready_s"] == pytest.approx(-110.0) and v[0]["via"] == "promotion"
    assert v[1]["kill_to_ready_s"] == pytest.approx(500.0) and v[1]["notice_to_ready_s"] == pytest.approx(600.0)
    assert v[1]["via"] == "replacement"
    assert c0["recovery_s"] == pytest.approx(500.0) and c0["lost_capacity_s"] == pytest.approx(500.0)
    assert c0["notice_to_ready_s"] == pytest.approx(600.0)
    # the replacement killed while loading (1100) and the idle standby (3000) lose no serving capacity
    assert cl[1]["k"] == 1 and cl[1]["k_serving"] == 0 and cl[1]["recovery_s"] == 0.0
    assert cl[2]["k_serving"] == 0
    s = R.victim_summary(cl)
    assert s["n_victims_recovered"] == 2 and s["n_victims_censored"] == 0
    assert s["kill_to_ready_median_s"] == pytest.approx(-110.0)  # lower median of {-110, 500}


def test_recovery_censored():
    cl = R.clusters_from_instances([{"id": 0, "standby": False, "end_kind": "provider_kill", "ended_s": 10.0, "noticed_s": 0.0}])
    assert cl[0]["censored"] and math.isnan(cl[0]["recovery_s"])


# ------------------------------------------------------------------ TTFT overhead sensitivity
def _run_dir(tmp_path, reqs, n_slo):
    d = tmp_path / "run"
    d.mkdir()
    (d / "run.toml").write_text('[[slo]]\nname = "interactive"\nttft = { a_s = 1.0, b_s_per_input_token = 0.001 }\ntpot_max_s = 0.1\n')
    (d / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in reqs) + "\n")
    return {"status": "ok", "run_dir": str(d), f"n_slo__{SLO}": n_slo, "n_counted": 3,
            "hist_ttft": json.dumps(H.from_samples([r["ttft_s"] for r in reqs if r["ttft_s"] is not None]))}


def test_ttft_overhead_per_request_and_histogram(tmp_path):
    reqs = [  # bounds: 1 + 0.001 * input
        {"unit": "u1", "counted": True, "ttft_s": 0.5, "input_tokens": 0, "slo_ok_by_L": {SLO: True}},
        {"unit": "u2", "counted": True, "ttft_s": 0.9, "input_tokens": 0, "slo_ok_by_L": {SLO: True}},     # fails at +0.3
        {"unit": "u3", "counted": True, "ttft_s": 0.9, "input_tokens": 500, "slo_ok_by_L": {SLO: True}},   # bound 1.5: ok
        {"unit": "u4", "counted": False, "ttft_s": 0.1, "input_tokens": 0, "slo_ok_by_L": {SLO: True}},    # not counted
    ]
    row = _run_dir(tmp_path, reqs, 3)
    out = Sx.add_columns(pd.DataFrame([row]), [0.0, 0.3])
    assert out.loc[0, "ttft_overhead_method"] == Sx.EXACT and out.loc[0, "ttft_overhead_check"] == "ok"
    assert out.loc[0, Sx.col(SLO, 0.0)] == 3 and out.loc[0, Sx.col(SLO, 0.3)] == 2
    # histogram fallback: shortest bound (a = 1 s) → both 0.9 s requests lost (approximate, per-token term ignored)
    approx = Sx.from_histogram(row, [0.0, 0.3], {SLO: (1.0, 0.001)})
    assert approx[SLO][0.0] == 3 and approx[SLO][0.3] == pytest.approx(1.0, abs=1e-9)
    # session units: one failing turn fails the session
    reqs2 = [dict(reqs[0], unit="s"), dict(reqs[1], unit="s"), dict(reqs[2], unit="t")]
    (tmp_path / "run" / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in reqs2) + "\n")
    res = Sx.per_request(tmp_path / "run", [0.0, 0.3], {SLO: (1.0, 0.001)})
    assert res[SLO] == {0.0: 2, 0.3: 1}


def test_overhead_columns_reach_tables():
    df = _sweep(2, 2)
    df[Sx.col(SLO, 0.0)] = df[f"n_slo__{SLO}"]
    df[Sx.col(SLO, 0.3)] = df[f"n_slo__{SLO}"] - 5
    df["ttft_overhead_method"] = Sx.APPROX
    ctx = _ctx(df, ttft_overheads=[0.0, 0.3])
    d, _ = C.direct(ctx)
    r = d[(d.cand == "a") & (d.cell == "E10")].iloc[0]
    assert r["Q@ttft+0.3s"] == pytest.approx(0.990) and r["J@ttft+0.3s"] > r["J"]
    assert C.overhead_method(d) == Sx.APPROX


# ------------------------------------------------------------------ timing model, CLI
def test_mixed_timing_models_rejected():
    df = pd.DataFrame({"experiment": ["x", "x", "y"], "timing_model": ["aisim", "analytic", "analytic"]})
    with pytest.raises(Lg.MixedTimingModelError):
        Lg.check_timing_model(df)
    Lg.check_timing_model(df[df.experiment != "x"])


def test_cli_figures_and_report_from_ledger(tmp_path):
    from analysis.__main__ import main

    p = tmp_path / "ledger.parquet"
    _sweep(3, 3).to_parquet(p, index=False)
    assert main(["figures", str(p), "--out", str(tmp_path / "figs"), "--q-min", "0.99", "--only", "F1,F2,F7",
                 "--resamples", "100", "--data-root", str(tmp_path)]) == 0
    side = json.loads((tmp_path / "figs" / "f1_breakeven.json").read_text())
    assert side["sources"][0]["sha256"] and side["ttft_overheads_s"] == [0.0, 0.3]
    assert main(["report", str(p), "--out", str(tmp_path / "rep"), "--resamples", "100", "--no-figures",
                 "--filter", "meta_cell!=E1", "--data-root", str(tmp_path)]) == 0
    text = (tmp_path / "rep" / "report.md").read_text()
    assert "Regret of the failure-agnostic choice" in text and "E10" in text and "| E1 |" not in text
