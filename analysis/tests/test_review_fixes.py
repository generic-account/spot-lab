"""Regression tests for the review of the audit fixes (docs/design/reviews/results-audit-fixes.md):
exact ties reported as sets with held-out ranges, the plan join, the CSV report's schema, figure
evidence and exclusions, break-even references, planned-but-empty cells and partitions, and F3
pairing. The sizing and ff_rebill items are in tools/tests/test_search_v3.py (``test_review_*``)."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from analysis import estimators as E
from analysis.coverage import PlanIndex
from analysis.figures import compute as C
from analysis.tests.test_figures import SLO
from analysis.tests.test_results_audit import (E3, E10, N_SEL, REPS, cand_attrs, ctx_of, lrow, pkey, write_plan)

PLANNED_TOML = """[environment]
h_per_instance_day = 10.0
[environment.process]
name = "trace"
files = [{ file = "traces/good.json" }]
"""


# ---------------------------------------------------------------- owner decision: ties are sets
POL = {"p1": "drain", "p2": "replay", "p3": "restart", "p4": "migrate"}
LH = {"p1": 200.0, "p2": 120.0, "p3": 150.0, "p4": 180.0}


def _four_way_tie(tmp_path, drop=()):
    """Four policy siblings: one fleet, identical failure-free runs (the h = 10 c_A tie in the
    saved sweep), different costs under failures (p2 cheapest)."""
    rows = [lrow(c, r, "failure_free", 100.0, "FF", policy=POL[c]) for c in POL for r in REPS]
    rows += [lrow(c, r, "long_horizon", LH[c], "E10", 10.0, "FF", policy=POL[c]) for c in POL for r in REPS
             if (c, r) not in drop]
    runs = [("failure_free", "FF", c, r) for c in POL for r in REPS]
    runs += [("long_horizon", "E10", c, r) for c in POL for r in REPS]
    plan = write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs(policy=p) for c, p in POL.items()}, sizing_q=0.95)
    return rows, plan


def test_review_four_way_tie_is_a_set_with_a_regret_range(tmp_path):
    rows, plan = _four_way_tie(tmp_path)
    res = E.regret(pd.DataFrame(rows), "E10", SLO, 0.95, plan=PlanIndex.load(plan), resamples=50)
    assert res.set_A == ["p1", "p2", "p3", "p4"] and res.set_F == ["p2"]
    d = res.as_dict()
    assert d["c_A"] == "p1;p2;p3;p4" and d["c_A_n"] == 4, "no single winner reaches the output"
    for c, p in POL.items():
        assert c in d["c_A_members"] and p in d["c_A_members"], "every member with its fleet and policy"
    # Held-out J: p1 0.2, p2 0.12, p3 0.15, p4 0.18; c_F = p2 (0.12). Range over the tied pairs.
    assert d["regret_min"] == pytest.approx(0.0) and d["regret_max"] == pytest.approx(0.08)
    assert d["regret_min_pair"].startswith("p2") and d["regret_max_pair"].startswith("p1")
    assert d["J_heldout_cA_min"] == pytest.approx(0.12) and d["J_heldout_cA_max"] == pytest.approx(0.2)
    assert math.isnan(d["regret_value"]), "no point estimate for a tied set"
    # Reported the same way through the figure / Markdown table path.
    reg, _ = C.regret(ctx_of(rows, plan))
    r = reg.set_index("cell").loc["E10"]
    assert r["c_A_n"] == 4 and r["regret_max"] == pytest.approx(0.08)


def test_review_tied_member_without_heldout_makes_the_range_undefined(tmp_path):
    rows, plan = _four_way_tie(tmp_path, drop={("p3", 3)})
    d = E.regret(pd.DataFrame(rows), "E10", SLO, 0.95, plan=PlanIndex.load(plan), resamples=50).as_dict()
    assert d["c_A_n"] == 4, "the set is not shrunk to the members with held-out runs"
    assert math.isnan(d["regret_min"]) and math.isnan(d["regret_max"])
    assert "p3" in d["regret_range_status"]


# ---------------------------------------------------------------- issue 1: the plan join
def _join_case(tmp_path, mutate):
    rows = [lrow(c, r, "long_horizon", v, "E10", 10.0, "FF", trace_file="good", process_name="trace", h_declared=10.0)
            for c, v in (("a", 200.0), ("b", 100.0)) for r in REPS]
    mutate(rows)
    runs = [("long_horizon", "E10", c, r) for c in "ab" for r in REPS]
    plan = write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs() for c in "ab"}, sizing_q=0.95,
                      toml={("long_horizon", "E10"): PLANNED_TOML})
    t = E.pooled_table(pd.DataFrame(rows), "E10", SLO, plan=PlanIndex.load(plan)).set_index("meta_candidate_key")
    return t


def _set(rows, cand, rep, **kw):
    for r in rows:
        if r["meta_candidate_key"] == cand and r["rep"] == rep:
            r.update(kw)


def test_review_join_requires_the_recorded_seed(tmp_path):
    t = _join_case(tmp_path, lambda rows: _set(rows, "b", 2, rep_seed=None))
    assert not t.loc["b", "complete"] and "not recorded" in t.loc["b", "excluded_reason"]
    assert t.loc["a", "complete"]


def test_review_join_rejects_an_unplanned_key(tmp_path):
    t = _join_case(tmp_path, lambda rows: _set(rows, "b", 2, planner_key="pk-something-else"))
    assert not t.loc["b", "complete"] and "unplanned key" in t.loc["b", "excluded_reason"]


def test_review_join_matches_the_rebilled_sibling_key(tmp_path):
    """A failure-free sibling (rebilled from representative a's runs) matches only rows carrying
    its own ``<a's key>+rebill:s`` key; a row with the representative's plain key is not it."""
    runs = [("failure_free", "FF", "a", r) for r in REPS]
    plan = write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs() for c in "as"}, sizing_q=0.95)
    lines = [json.loads(x) for x in (plan / "plan.jsonl").read_text().splitlines()]
    for x in lines:
        x["meta"]["ff_siblings"] = [{"candidate_key": "s"}]
    (plan / "plan.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
    rows = [lrow("a", r, "failure_free", 100.0, "FF") for r in REPS]
    rows += [lrow("s", r, "failure_free", 90.0, "FF", planner_key=pkey("failure_free", "FF", "a", r) + "+rebill:s")
             for r in REPS]
    t = E.pooled_table(pd.DataFrame(rows), "FF", SLO, mode="failure_free", plan=PlanIndex.load(plan))
    t = t.set_index("meta_candidate_key")
    assert t.loc["s", "complete"] and t.loc["a", "complete"]
    _set(rows, "s", 2, planner_key=pkey("failure_free", "FF", "a", 2))
    t = E.pooled_table(pd.DataFrame(rows), "FF", SLO, mode="failure_free", plan=PlanIndex.load(plan))
    t = t.set_index("meta_candidate_key")
    assert not t.loc["s", "complete"] and "unplanned key" in t.loc["s", "excluded_reason"]


def test_review_join_checks_inputs_against_the_plan_not_the_mode(tmp_path):
    """Every candidate ran the same wrong trace: the modal value agrees with itself, the plan does not."""
    def wrong(rows):
        for r in rows:
            r["trace_file"] = "bad"
    t = _join_case(tmp_path, wrong)
    assert not t["complete"].any() and all("trace_file" in x for x in t["excluded_reason"])
    t = _join_case(tmp_path, lambda rows: _set(rows, "a", 3, h_declared=3.0))
    assert not t.loc["a", "complete"] and "h_declared" in t.loc["a", "excluded_reason"]


# ---------------------------------------------------------------- issue 2: the legacy CSV report
def _report(tmp_path, monkeypatch, rows, plan):
    import analysis.__main__ as M

    monkeypatch.setattr(M.L, "build", lambda runs, plan_dir=None: pd.DataFrame(rows))
    runs = tmp_path / "runs"
    runs.mkdir(exist_ok=True)
    return M.report(runs, SLO, None, 20, plan), runs / "report"


def test_review_csv_report_survives_an_all_incomplete_cell(tmp_path, monkeypatch):
    rows = [lrow(c, r, "failure_free", 100.0, "FF") for c in "ab" for r in REPS]
    rows += [lrow(c, r, "long_horizon", 150.0, "E10", 10.0, "FF") for c in "ab" for r in REPS if r != 3]
    runs = [("failure_free", "FF", c, r) for c in "ab" for r in REPS] + [("long_horizon", "E10", c, r) for c in "ab" for r in REPS]
    plan = write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs() for c in "ab"}, sizing_q=0.95)
    res, out = _report(tmp_path, monkeypatch, rows, plan)
    par = pd.read_csv(out / "pareto.csv")
    assert not par["pareto"].any() and par["excluded_reason"].str.contains("missing").all()
    assert res["c_A"]["FF"] == "a;b", "an exact failure-free tie is reported as the set"


def test_review_csv_report_with_disjoint_variant_cells(tmp_path, monkeypatch):
    """BF16 candidates planned at E10 only, FP8 at E3 only: no empty opposite partitions."""
    rows = [lrow(c, r, "failure_free", 100.0 + i, "FF", variant=v) for i, (c, v) in enumerate((("a", ""), ("f", "fp8")))
            for r in REPS]
    rows += [lrow("a", r, "long_horizon", 150.0, "E10", 10.0, "FF") for r in REPS]
    rows += [lrow("f", r, "long_horizon", 90.0, "E3", 3.0, "FF", variant="fp8") for r in REPS]
    runs = [("failure_free", "FF", c, r) for c in "af" for r in REPS]
    runs += [("long_horizon", "E10", "a", r) for r in REPS] + [("long_horizon", "E3", "f", r) for r in REPS]
    plan = write_plan(tmp_path / "plan", runs, [E3, E10], {"a": cand_attrs(), "f": cand_attrs(variant="fp8")},
                      sizing_q=0.95)
    res, out = _report(tmp_path, monkeypatch, rows, plan)
    reg = pd.read_csv(out / "regret.csv")
    assert sorted(zip(reg["cell"], reg["variant"])) == [("E10", "default"), ("E3", "fp8")]


# ---------------------------------------------------------------- issue 3: figure evidence and exclusions
def _f2(tmp_path, rows, plan):
    from analysis.figures import figs as F

    ctx = ctx_of(rows, plan)
    out = tmp_path / "fig"
    out.mkdir(exist_ok=True)
    prov = F.f2(ctx, out)
    return prov, pd.read_csv(out / "f2_regret_pareto.csv")


def _pareto_rows(lh, drop=()):
    rows = []
    for cell, h in (("E3", 3.0), ("E10", 10.0)):
        rows += [lrow(c, r, "failure_free", 100.0, "FF") for c in lh for r in REPS] if cell == "E3" else []
        rows += [lrow(c, r, "long_horizon", v * (1 + 0.1 * (cell == "E10")), cell, h, "FF", ttft=t)
                 for c, (v, t) in lh.items() for r in REPS if (c, r, cell) not in drop]
    return rows


LH3 = {"a": (200.0, 0.4), "b": (100.0, 0.6), "c": (150.0, 0.5)}


def test_review_timed_out_candidate_is_listed_not_drawn(tmp_path):
    """b (cheapest) timed out on held-out rep 3 at E10: its surviving-rep J is not plotted (nor
    drawn as a c_A / c_F marker, though selection on the selection reps may still name it); it is
    listed with its reason, and the panel is exploratory (the front is partial)."""
    rows = _pareto_rows(LH3, drop={("b", 3, "E10")})
    runs = [(m, cell, c, r) for c in LH3 for r in REPS for m, cell in
            (("failure_free", "FF"), ("long_horizon", "E3"), ("long_horizon", "E10"))]
    plan = write_plan(tmp_path / "plan", runs, [E3, E10], {c: cand_attrs() for c in LH3}, sizing_q=0.95)
    prov, csv = _f2(tmp_path, rows, plan)
    e10 = next(p for p in prov["panels"].values() if p.get("cell") == "E10" and "excluded" in p)
    assert e10["evidence"] == "exploratory" and [x["cand"] for x in e10["excluded"]] == ["b"]
    assert "missing" in e10["excluded"][0]["reason"] and e10["n_candidates"] == 2, "b is not among the drawn points"
    b = csv[(csv["cell"] == "E10") & (csv["cand"] == "b")]
    assert len(b) and b["J"].isna().all() and not b["pareto"].astype(bool).any(), "kept J of the surviving reps"
    e3 = next(p for p in prov["panels"].values() if p.get("cell") == "E3" and "excluded" in p)
    assert e3["evidence"] == "official" and e3["excluded"] == []


def test_review_unplanned_cell_and_missing_rival_are_not_official(tmp_path):
    """A plan for E10 does not make an unplanned E3 official; at E10 a planned rival without any
    row makes the completed candidates' front exploratory."""
    rows = _pareto_rows(LH3, drop={("c", r, "E10") for r in REPS})
    runs = [(m, cell, c, r) for c in LH3 for r in REPS for m, cell in (("failure_free", "FF"), ("long_horizon", "E10"))]
    plan = write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs() for c in LH3}, sizing_q=0.95)
    prov, csv = _f2(tmp_path, rows, plan)
    panels = {p["cell"]: p for p in prov["panels"].values() if p.get("cell") and "excluded" in p}
    assert panels["E3"]["evidence"] == "exploratory", "the cell is not in the plan"
    assert panels["E10"]["evidence"] == "exploratory" and [x["cand"] for x in panels["E10"]["excluded"]] == ["c"]
    t = C.direct(ctx_of(rows, plan))[0]
    t = t[t["cell"] == "E10"]
    assert (t["evidence"] == "exploratory").all() and t["evidence_reason"].str.contains("1/3 planned").all()


# ---------------------------------------------------------------- issue 4: break-even against its own reference
def test_review_break_even_uses_its_own_failure_free_reference(tmp_path):
    cells = [{"key": "FFa"}, {"key": "FFb"},
             {"key": "Ea", "ff_cell": "FFa", "h_per_instance_day": 10.0, "headline": True},
             {"key": "Eb", "ff_cell": "FFb", "h_per_instance_day": 10.0}]
    od = {"FFa": 400.0, "FFb": 200.0}
    rows, runs = [], []
    for ffc, ec in (("FFa", "Ea"), ("FFb", "Eb")):
        rows += [lrow("od" + ffc, r, "failure_free", od[ffc], ffc, aggregated_spot_fraction=0.0) for r in REPS]
        rows += [lrow("s" + ffc, r, "failure_free", 50.0, ffc) for r in REPS]
        rows += [lrow("s" + ffc, r, "long_horizon", 100.0, ec, 10.0, ffc) for r in REPS]
        runs += [("failure_free", ffc, c + ffc, r) for c in ("od", "s") for r in REPS]
        runs += [("long_horizon", ec, c + ffc, r) for c in ("od", "s") for r in REPS]
    attrs = {f"od{f}": cand_attrs(spot=0.0) for f in od} | {f"s{f}": cand_attrs() for f in od}
    plan = write_plan(tmp_path / "plan", runs, cells, attrs, sizing_q=0.95)
    env = E.f1_envelope(pd.DataFrame(rows), SLO, 0.95, plan=PlanIndex.load(plan))
    pts = env[env["policy_label"] != "all_on_demand"].set_index("cell")
    assert pts.loc["Ea", "vs_all_on_demand_min"] == pytest.approx(0.25)  # 0.1 / 0.4, not / 0.2
    assert pts.loc["Eb", "vs_all_on_demand_min"] == pytest.approx(0.5)
    # Without its reference the ratio is undefined, never another cell's.
    rows = [r for r in rows if r["meta_candidate_key"] != "odFFb"]
    attrs.pop("odFFb")
    plan = write_plan(tmp_path / "plan2", [x for x in runs if x[2] != "odFFb"], cells, attrs, sizing_q=0.95)
    env = E.f1_envelope(pd.DataFrame(rows), SLO, 0.95, plan=PlanIndex.load(plan))
    pb = env[(env["cell"] == "Eb") & (env["policy_label"] != "all_on_demand")].iloc[0]
    assert math.isnan(pb["vs_all_on_demand_min"]) and "FFb" in pb["vs_all_on_demand_reason"]


# ---------------------------------------------------------------- issue 5: planned cells / partitions never vanish
def test_review_planned_cell_with_no_ok_rows_is_reported(tmp_path):
    rows = [lrow(c, r, "failure_free", 100.0, "FF") for c in "ab" for r in REPS]
    rows += [lrow(c, r, "long_horizon", 150.0, "E10", 10.0, "FF") for c in "ab" for r in REPS]
    rows += [lrow(c, r, "long_horizon", 150.0, "E3", 3.0, "FF", status="error") for c in "ab" for r in REPS]
    runs = [(m, cell, c, r) for c in "ab" for r in REPS for m, cell in
            (("failure_free", "FF"), ("long_horizon", "E3"), ("long_horizon", "E10"))]
    plan = write_plan(tmp_path / "plan", runs, [E3, E10], {c: cand_attrs() for c in "ab"}, sizing_q=0.95)
    reg, _ = C.regret(ctx_of(rows, plan))
    r = reg.set_index("cell")
    assert "E3" in r.index and "insufficient coverage" in r.loc["E3", "coverage_status"]
    assert r.loc["E10", "coverage_status"] == ""


def test_review_planned_fp8_partition_without_rows_is_reported(tmp_path):
    from analysis import mdreport
    from analysis.__main__ import variant_parts

    rows = [lrow("a", r, "failure_free", 100.0, "FF") for r in REPS]
    runs = [("failure_free", "FF", c, r) for c in "af" for r in REPS]
    plan = write_plan(tmp_path / "plan", runs, [E10], {"a": cand_attrs(), "f": cand_attrs(variant="fp8")}, sizing_q=0.95)
    parts = variant_parts(ctx_of(rows, plan), tmp_path / "out")
    assert [p[1].name for p in parts] == ["variant-default", "variant-fp8"]
    fp8 = parts[1][0]
    assert not len(fp8.df)
    p = mdreport.write_stub(fp8, parts[1][1])
    assert "insufficient coverage" in p.read_text()
    assert json.loads((parts[1][1] / "coverage.json").read_text())["status"] == "insufficient_coverage"
    assert "insufficient coverage" in mdreport.write_index(ctx_of(rows, plan), tmp_path / "out", parts).read_text()


def test_review_inputs_from_two_plans_are_refused(tmp_path):
    from analysis.figures.context import load

    leds = []
    for i in range(2):
        d = tmp_path / f"exp{i}"
        write_plan(d / "plan", [], [E10], {"a": cand_attrs()})
        (d / "runs").mkdir(parents=True)
        led = d / "runs" / "ledger.parquet"
        pd.DataFrame([lrow("a", 0, "failure_free", 100.0, "FF")]).to_parquet(led)
        leds.append(led)
    import analysis.figures.context as X

    orig = X.find_plan_dir
    X.find_plan_dir = lambda p: p.parent / "plan"
    try:
        with pytest.raises(ValueError, match="different plans"):
            load(leds)
        _, _, plan = load(leds, plan_dir=tmp_path / "exp0" / "plan")
        assert plan == tmp_path / "exp0" / "plan"
    finally:
        X.find_plan_dir = orig


# ---------------------------------------------------------------- issue 6: F3 pairing
def _ec(rows, cells):
    plan = write_plan(cells[0], [], cells[1], {"a": cand_attrs()})
    return C.pairs(ctx_of(rows, plan))


def _ec_rows(**base_kw):
    b = dict(split="selection", pair_id="p0", arm="base", k=1)
    b.update(base_kw)
    base_rep = b.pop("rep", 0)
    return [lrow("a", base_rep, "event_conditioned", 100.0, "ECB", 0.0, **b),
            lrow("a", 0, "event_conditioned", 120.0, "EC3", 3.0, split="selection", pair_id="p0", arm="event", k=1)]


EC_CELLS = [dict(E3, ec_cell="EC3", ec_base_cell="ECB")]


def test_review_f3_duplicate_base_records_are_deduplicated(tmp_path):
    rows = _ec_rows()
    rows.append(dict(rows[0], source="other-ledger"))  # the same run in two ledgers
    p = _ec(rows, (tmp_path / "plan", EC_CELLS))
    assert len(p) == 1 and p["dC"].iloc[0] == pytest.approx(20.0) and p.attrs["excluded"] == []


def test_review_f3_conflicting_or_mismatched_bases_are_listed(tmp_path):
    rows = _ec_rows()
    rows.append(dict(rows[0], planner_key="pk-another-run", cost=90.0))
    p = _ec(rows, (tmp_path / "plan", EC_CELLS))
    assert len(p) == 0 and "conflicting" in p.attrs["excluded"][0]["reason"]
    for kw, word in (({"rep_seed": "s9"}, "rep_seed"), ({"rep": 1}, "rep"), ({"split": "heldout"}, "split")):
        p = _ec(_ec_rows(**kw), (tmp_path / f"plan_{word}", EC_CELLS))
        assert len(p) == 0 and word in p.attrs["excluded"][0]["reason"], kw
    p = _ec(_ec_rows()[1:], (tmp_path / "plan_none", EC_CELLS))
    assert "no base arm" in p.attrs["excluded"][0]["reason"]


# ---------------------------------------------------------------- minor: brief outputs carry the label
def test_review_brief_outputs_are_labelled_exploratory(tmp_path, monkeypatch):
    """The research brief's generated CSVs and charts carry the exploratory label (not just its
    source): every CSV goes through write_csv, every chart through save_labelled."""
    import re
    import sys
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = Path(__file__).resolve().parents[1] / "research/f1f2_v3_brief"
    monkeypatch.syspath_prepend(str(d))
    sys.modules.pop("phase2", None)
    import phase2 as B

    src = (d / "phase2.py").read_text()
    body = src.split("def save_labelled", 1)[1]
    assert not re.search(r"\.to_csv\(", body.split("\n", 4)[-1]), "every CSV is written through write_csv"
    assert not re.search(r"(?<![_\w])save\(fig", body.split("\n", 4)[-1]), "every chart is saved through save_labelled"
    out = pd.read_csv(B.write_csv(pd.DataFrame({"x": [1.0, 2.0]}), tmp_path / "t.csv", index=False))
    assert (out["evidence"] == "exploratory").all()
    seen = {}
    monkeypatch.setattr(B, "save", lambda fig, name: seen.setdefault(name, [t.get_text() for t in fig.texts]))
    fig, _ = plt.subplots()
    B.save_labelled(fig, "p2_test")
    plt.close(fig)
    assert any("EXPLORATORY" in t for t in seen["p2_test"])


def test_round3_pareto_uses_only_the_validated_run(tmp_path):
    def add_stale(rows):
        correct = next(r for r in rows if r["meta_candidate_key"] == "b" and r["rep"] == 2)
        stale = lrow("b", 2, "long_horizon", 900.0, "E10", 10.0, "FF", n_slo=100, ttft=7.0,
                     planner_key="stale", trace_file="good", process_name="trace", h_declared=10.0)
        rows.insert(rows.index(correct), stale)

    expected = _join_case(tmp_path / "clean", lambda rows: None)
    result = _join_case(tmp_path / "stale", add_stale)
    pd.testing.assert_series_equal(result.loc["b"], expected.loc["b"])


@pytest.mark.parametrize("no_heldout", [False, True])
def test_round3_f2_panel_f_requires_complete_heldout_rows(tmp_path, no_heldout):
    from analysis.figures import figs as F

    rows = _pareto_rows(LH3)
    for row in rows:
        if row["mode"] == "long_horizon" and row["split"] == "heldout":
            if no_heldout or (row["meta_cell"] == "E10" and row["meta_candidate_key"] == "b" and row["rep"] == 3):
                row["status"] = "timeout"
    runs = [(m, cell, c, r) for c in LH3 for r in REPS
            for m, cell in (("failure_free", "FF"), ("long_horizon", "E3"), ("long_horizon", "E10"))]
    plan = write_plan(tmp_path / "plan", runs, [E3, E10], {c: cand_attrs() for c in LH3})
    panel = F.f2(ctx_of(rows, plan), tmp_path)["panels"]["f"]
    table = pd.read_csv(tmp_path / "f2_regret_pareto.csv")
    family = table[table["panel"] == "requirements"]
    if no_heldout:
        assert family.empty and panel["status"] == "insufficient"
    else:
        assert panel["cell"] == "E10" and set(family["cand"]) == {"a", "c"}


@pytest.mark.parametrize("estimator", ["f1", "regret"])
def test_round3_nan_tied_member_invalidates_heldout_ranges(tmp_path, estimator):
    rows = [lrow(c, r, "failure_free", 100.0, "FF") for c in "ab" for r in REPS]
    rows += [lrow(c, r, "long_horizon", 200.0, "E10", 10.0, "FF",
                  n_slo=0 if c == "b" and r >= N_SEL else 1000) for c in "ab" for r in REPS]
    runs = [(row["mode"], row["meta_cell"], row["meta_candidate_key"], row["rep"]) for row in rows]
    plan = PlanIndex.load(write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs() for c in "ab"}))
    df = pd.DataFrame(rows)
    if estimator == "f1":
        point = E.f1_envelope(df, SLO, 0.95, plan=plan).iloc[0]
        assert point["chosen"] == "a;b" and point["range_status"].startswith("undefined")
        assert pd.isna(point[["J_min", "J_max", "premium_min", "premium_max"]]).all()
        return
    regret = E.regret(df, "E10", SLO, 0.95, plan=plan, resamples=20).as_dict()
    assert regret["c_A"] == regret["c_F"] == "a;b"
    assert regret["regret_range_status"].startswith("undefined")
    for key in ("regret_min", "regret_max", "J_heldout_cA_min", "J_heldout_cA_max"):
        assert math.isnan(regret[key])


@pytest.mark.parametrize("fields", [{"process_name": None}, {"h_declared": math.nan}])
def test_round3_plan_join_requires_declared_draw_metadata(tmp_path, fields):
    t = _join_case(tmp_path, lambda rows: _set(rows, "b", 2, **fields))
    assert t.loc["a", "complete"] and not t.loc["b", "complete"]
    assert next(iter(fields)) in t.loc["b", "excluded_reason"]


def test_round3_plan_join_rejects_unreadable_planned_toml(tmp_path):
    rows = [lrow("a", r, "long_horizon", 100.0, "E10", 10.0, "FF",
                 trace_file="good", process_name="trace", h_declared=10.0) for r in REPS]
    runs = [("long_horizon", "E10", "a", r) for r in REPS]
    path = write_plan(tmp_path / "plan", runs, [E10], {"a": cand_attrs()},
                      toml={("long_horizon", "E10"): PLANNED_TOML})
    (path / "runs" / f"{pkey('long_horizon', 'E10', 'a', 2)}.toml").unlink()
    t = E.pooled_table(pd.DataFrame(rows), "E10", SLO, plan=PlanIndex.load(path))
    assert not t["complete"].iloc[0] and "TOML" in t["excluded_reason"].iloc[0]


@pytest.mark.parametrize("figure", ["f1", "f2"])
def test_round3_f1_and_f2_draw_tied_ranges(tmp_path, monkeypatch, figure):
    from matplotlib.collections import LineCollection
    from analysis.figures import figs as F

    attrs = {c: cand_attrs(spot=float(c in "ab")) for c in ("a", "b", "od1", "od2")}
    rows = [lrow(c, r, "failure_free", 100.0 if c in "ab" else (200.0 if r < N_SEL else cost), "FF",
                 aggregated_spot_fraction=attrs[c]["aggregated_spot_fraction"])
            for c, cost in (("a", 100), ("b", 100), ("od1", 170), ("od2", 240)) for r in REPS]
    cells = [E10, dict(E10, key="E10b")]
    rows += [lrow(c, r, "long_horizon", 150.0 if r < N_SEL else cost, cell["key"], 10.0, "FF", meta_B=B)
             for cell, B in zip(cells, (0.1, 0.3)) for c, cost in (("a", 160), ("b", 200)) for r in REPS]
    runs = [(r["mode"], r["meta_cell"], r["meta_candidate_key"], r["rep"]) for r in rows]
    plan = write_plan(tmp_path / "plan", runs, cells, attrs)
    ctx = ctx_of(rows, plan)
    charts = {}
    finish = F._finish

    def capture(ctx, fig, out, name, *args, **kwargs):
        charts[name] = fig.axes
        return finish(ctx, fig, out, name, *args, **kwargs)

    monkeypatch.setattr(F, "_finish", capture)
    if figure == "f1":
        p1 = F.f1(ctx, tmp_path)["panels"]["slice0"]
        ref = p1["all_on_demand"]
        assert ref["chosen"] == "od1;od2" and ref["J"] is None
        assert [ref["J_min"], ref["J_max"]] == pytest.approx([0.17, 0.24])
        assert p1["n_no_heldout"] == 0
        ax = charts["f1_breakeven"][0]
        assert any(np.allclose(p.get_ydata(), [0.24, 0.24]) for p in ax.lines if len(p.get_ydata()) == 2)
        return
    p2 = F.f2(ctx, tmp_path)["panels"]["c"]
    assert p2["status"] == "ok"
    axc = charts["f2_regret_pareto"][2]
    segments = [s for coll in axc.collections if isinstance(coll, LineCollection) for s in coll.get_segments() if len(s)]
    assert len(segments) == 2
    for segment, B in zip(segments, (0.1, 0.3)):
        assert segment[:, 0] == pytest.approx([B, B])
        assert segment[:, 1] == pytest.approx([-0.04, 0.04])


@pytest.mark.parametrize("failed_rows_recorded", [True, False])
def test_round3_csv_preserves_all_failed_planned_cell_and_both_variants(tmp_path, monkeypatch, failed_rows_recorded):
    variants = {"a": "", "b": "fp8"}
    rows = [lrow(c, r, "failure_free", 100.0, "FF", variant=v) for c, v in variants.items() for r in REPS]
    rows += [lrow(c, r, "long_horizon", 100.0, "E10", 10.0, "FF", variant=v, status="timeout")
             for c, v in variants.items() for r in REPS]
    runs = [(r["mode"], r["meta_cell"], r["meta_candidate_key"], r["rep"]) for r in rows]
    plan = write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs(variant=v) for c, v in variants.items()})
    if not failed_rows_recorded:
        rows = [row for row in rows if row["mode"] == "failure_free"]
    _, out = _report(tmp_path, monkeypatch, rows, plan)
    for name in ("regret", "regret_by_variant", "pareto"):
        table = pd.read_csv(out / f"{name}.csv")
        assert set(zip(table["cell"], table["variant"])) == {("E10", "default"), ("E10", "fp8")}
    reason = "timeout" if failed_rows_recorded else "missing"
    assert not table["complete"].any() and table["excluded_reason"].str.contains(reason).all()


@pytest.mark.parametrize("mutation", [{"cost": 90.0}, {"rep_seed": "s9"}, {"rep_seed": None}])
def test_round3_f3_rejects_same_key_conflicts_and_unverifiable_draws(tmp_path, mutation):
    rows = _ec_rows()
    if mutation == {"rep_seed": None}:
        rows[0].update(mutation)
        reason = "rep_seed"
    else:
        rows.append(dict(rows[0], **mutation))
        reason = "conflicting"
    p = _ec(rows, (tmp_path / "plan", EC_CELLS))
    assert p.empty and reason in p.attrs["excluded"][0]["reason"]


@pytest.mark.parametrize("tied_F", [False, True])
def test_round3_first_order_regret_reports_sets_and_heldout_ranges(tied_F):
    from analysis.tests.test_estimators import SLO as fo_slo, _fo_ledger

    df = _fo_ledger({"a": 40.0, "b": 10.0}, {"a": 100.0, "b": 100.0})
    if tied_F:
        same_cost = (df["meta_candidate_key"] == "a") & (df["arm"] == "event") & (df["split"] == "selection")
        df.loc[same_cost, "cost"] = 60.0
    cell = {"key": "E", "ff_cell": "FF", "ec_cell": "EC"}
    result = E.first_order_regret(df, cell, lambda c, cl: {1: 1.0 / 86400.0}, fo_slo, 0.9, resamples=20)
    d = result.as_dict()
    assert result.c_A is None and d["c_A"] == "a;b"
    assert d["c_F"] == ("a;b" if tied_F else "b")
    assert math.isnan(d["regret_value"])
    assert d["p_differ"] == 0.0
    assert d["regret_min"] == pytest.approx((-30.0 if tied_F else 0.0) / 990.0)
    assert d["regret_max"] == pytest.approx(30.0 / 990.0)
    assert [d["J_heldout_cA_min"], d["J_heldout_cA_max"]] == pytest.approx([110 / 990, 140 / 990])

    missing = ((df["meta_candidate_key"] == "a") & (df["arm"] == "event") &
               (df["split"] == "heldout") & (df["t0_index"] == 3))
    d = E.first_order_regret(df[~missing], cell, lambda c, cl: {1: 1.0 / 86400.0}, fo_slo, 0.9).as_dict()
    assert d["c_A"] == "a;b" and d["regret_range_status"].startswith("undefined")
    assert math.isnan(d["regret_min"]) and math.isnan(d["regret_max"])



def test_round3_first_order_regret_requires_planned_heldout_event_arms(tmp_path):
    from analysis.tests.test_estimators import SLO as fo_slo, _fo_ledger

    df = _fo_ledger({"a": 40.0, "b": 10.0}, {"a": 100.0, "b": 100.0})
    cell = {"key": "E", "ff_cell": "FF", "ec_cell": "EC"}
    ff = df[df["mode"] == "failure_free"]
    runs = [("failure_free", "FF", c, r) for c, r in zip(ff["meta_candidate_key"], ff["rep"])]
    path = write_plan(tmp_path / "plan", runs, [cell], {c: cand_attrs() for c in "ab"})
    df["rep_seed"] = df["rep"].map(lambda r: f"s{r}")
    df["planner_key"] = pd.Series(index=df.index, dtype=object)
    with (path / "plan.jsonl").open("a") as file:
        for i, row in df.iterrows():
            c, r = row["meta_candidate_key"], row["rep"]
            if row["mode"] == "failure_free":
                df.at[i, "planner_key"] = pkey("failure_free", "FF", c, r)
                continue
            key = f"{row['pair_id']}-{row['arm']}"
            df.at[i, "planner_key"] = key
            meta = {"mode": "event_conditioned", "cell": "EC", "candidate_key": c, "split": row["split"],
                    "pair": {"pair_id": row["pair_id"], "arm": row["arm"]}}
            file.write(json.dumps(dict(planner_key=key, status="planned", meta=meta)) + "\n")
    plan = PlanIndex.load(path)
    rk = lambda c, cl: {1: 1.0 / 86400.0}
    full = E.first_order_regret(df, cell, rk, fo_slo, 0.9, plan=plan, resamples=20)
    assert full.range_status == "ok" and full.set_A == ["a", "b"]
    missing = df["split"].eq("heldout") & df["t0_index"].eq(3)
    result = E.first_order_regret(df[~missing], cell, rk, fo_slo, 0.9, plan=plan, resamples=20)
    assert result.set_A == ["a", "b"] and "incomplete" in result.range_status
    assert all(math.isnan(v) for v in result.regret_range())


def _plan_dirs_and_runs(tmp_path, recorded):
    """exp/plan (key x) and exp/plan_v2 (key y), each with plan.json + plan.jsonl; exp/runs
    holds skipped entries of both keys recording the plan dirs in ``recorded``."""
    exp = tmp_path / "exp"
    meta = {"mode": "failure_free", "candidate_key": "c", "cell": "F", "rep": 0, "split": "selection"}
    plans = {}
    for name, key in (("plan", "x"), ("plan_v2", "y")):
        d = plans[key] = exp / name
        d.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps({"cells": []}))
        (d / "plan.jsonl").write_text(json.dumps({"planner_key": key, "meta": meta}) + "\n")
    runs = exp / "runs"
    runs.mkdir()
    (runs / "index.jsonl").write_text("".join(
        json.dumps({"planner_key": k, "status": "infeasible(oom)", "dir": None, "run_id": None, "meta": meta,
                    "plan_dir": str(plans[recorded[k]])}) + "\n" for k in sorted(recorded)))
    return runs, plans


def test_load_prefers_the_index_plan_over_a_sibling(tmp_path):
    from analysis.figures.context import load

    runs, plans = _plan_dirs_and_runs(tmp_path, {"y": "y"})
    df, sources, plan = load([runs])
    assert plan.resolve() == plans["y"].resolve() and list(df["planner_key"]) == ["y"]
    assert sources[0]["plan_dir"] == str(plans["y"].resolve())


def test_load_refuses_two_recorded_plans_and_a_missing_named_plan(tmp_path):
    from analysis import ledger as L
    from analysis.figures.context import load

    runs, plans = _plan_dirs_and_runs(tmp_path, {"x": "x", "y": "y"})
    with pytest.raises(L.MultiplePlansError):
        load([runs])
    df, _, plan = load([runs], plan_dir=plans["x"])
    assert plan == plans["x"] and list(df["planner_key"]) == ["x"]
    with pytest.raises(FileNotFoundError, match="plan.jsonl"):
        load([runs], plan_dir=tmp_path / "missing")
