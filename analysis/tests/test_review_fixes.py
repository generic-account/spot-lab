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
