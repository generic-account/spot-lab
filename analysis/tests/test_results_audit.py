"""Regression tests for the results-pipeline audit (docs/design/reviews/results-audit-dec5.md).

Each test reproduces one finding's scenario on a synthetic ledger (and, where the finding is
about the plan join, a synthetic plan dir) and fails on the pre-fix code. The sizing and
ff_rebill findings are in tools/tests/test_search_v3.py (``test_audit_*``)."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import estimators as E
from analysis import recovery as R
from analysis.figures import compute as C
from analysis.figures.context import Context, build_context, enrich
from analysis.tests.test_figures import SLO
from analysis.tests.test_figures import _row as _frow

N_SEL = 2  # reps 0, 1 selection; 2, 3 held-out (the v3 layout)
REPS = range(4)


def _split(rep):
    return "selection" if rep < N_SEL else "heldout"


def pkey(mode, cell, cand, rep):
    return f"pk-{mode}-{cell}-{cand}-{rep}"


def lrow(cand, rep, mode, cost, cell, h=0.0, ff_cell=None, n_slo=1000, **kw):
    kw.setdefault("rep_seed", f"s{rep}")
    kw.setdefault("planner_key", pkey(mode, cell, cand, rep))
    kw.setdefault("env_id", f"env-{rep}")
    return _frow(cand, rep, mode, cost, n_slo, cell, h, ff_cell=ff_cell, n_sel=N_SEL, **kw)


def write_plan(d: Path, runs, cells, cands, *, sizing_q=None, spec=None, toml=None):
    """runs: [(mode, cell, cand, rep)]; cells: plan.json cells; cands: {key: candidates.parquet attrs};
    toml: optional {(mode, cell): run TOML text} written per planned run."""
    d.mkdir(parents=True, exist_ok=True)
    head = {c["key"] for c in cells if c.get("headline")}
    lines = []
    for i, (mode, cell, cand, rep) in enumerate(runs):
        meta = {"mode": mode, "cell": cell, "candidate_key": cand, "rep": rep, "split": _split(rep),
                "rep_seed": f"s{rep}"}
        if mode == "long_horizon":
            meta["headline_cell"] = cell if cell in head else ""
        key = pkey(mode, cell, cand, rep)
        line = {"planner_key": key, "status": "planned", "mode": mode, "meta": meta}
        if toml and (mode, cell) in toml:
            (d / "runs").mkdir(exist_ok=True)
            (d / "runs" / f"{key}.toml").write_text(toml[(mode, cell)])
            line["toml"] = f"runs/{key}.toml"
        lines.append(json.dumps(line))
    (d / "plan.jsonl").write_text("\n".join(lines) + "\n")
    doc = {"cells": cells}
    if spec is not None:
        from tools.common.files import sha256_file

        doc.update(spec=str(spec), spec_hash=sha256_file(spec)[:16])
    (d / "plan.json").write_text(json.dumps(doc))
    pd.DataFrame([dict(candidate_key=k, **v) for k, v in cands.items()]).to_parquet(d / "candidates.parquet")
    if sizing_q is not None:
        (d / "sizing.json").write_text(json.dumps({"q_min": sizing_q}))
    return d


def cand_attrs(spot=1.0, scope="all", variant="bf16", policy="drain"):
    return {"scope": scope, "variant": variant, "aggregated_spot_fraction": spot, "aggregated_standby": 0,
            "policy": policy}


FF_CELL = {"key": "FF"}
E3 = {"key": "E3", "ff_cell": "FF", "h_per_instance_day": 3.0}
E10 = {"key": "E10", "ff_cell": "FF", "h_per_instance_day": 10.0, "headline": True}


def ctx_of(df, plan_dir=None, q_min=0.95):
    return Context(df=enrich(pd.DataFrame(df)), slo=SLO, q_min=q_min, sources=[], resamples=100, plan_dir=plan_dir)


# ---------------------------------------------------------------- blocker 1: selection vs evaluation
def _two_cand(tmp_path, drop=()):
    """a: cheaper on the selection reps under failures; b: cheaper on the held-out reps."""
    lh = {"a": {0: 120, 1: 120, 2: 200, 3: 200}, "b": {0: 150, 1: 150, 2: 130, 3: 130}}
    rows = [lrow(c, r, "failure_free", 100.0 + (c == "b") * 10, "FF") for c in "ab" for r in REPS]
    rows += [lrow(c, r, "long_horizon", float(lh[c][r]), "E10", 10.0, "FF") for c in "ab" for r in REPS
             if (c, r) not in drop]
    runs = [("failure_free", "FF", c, r) for c in "ab" for r in REPS]
    runs += [("long_horizon", "E10", c, r) for c in "ab" for r in REPS]
    plan = write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs() for c in "ab"}, sizing_q=0.95)
    return rows, plan


def test_audit_b1_envelope_chosen_on_selection_and_undefined_on_incomplete_heldout(tmp_path):
    """The F1 point is frozen on the selection reps (a), evaluated on its held-out reps only, and
    undefined (never the surviving rep) when one planned held-out rep is missing."""
    rows, plan = _two_cand(tmp_path, drop={("a", 3)})
    env = C.f1_envelope(ctx_of(rows, plan))
    p = env[(env["cell"] == "E10") & (env["spot_class"] == "1")].iloc[0]
    assert p["chosen"] == "a" and math.isnan(p["J"]), "never evaluated on the surviving held-out rep"
    assert p["evidence"] == "exploratory" and "held-out incomplete" in p["evidence_reason"]
    rows, plan = _two_cand(tmp_path)
    env = C.f1_envelope(ctx_of(rows, plan))
    p = env[(env["cell"] == "E10") & (env["spot_class"] == "1")].iloc[0]
    assert p["chosen"] == "a" and p["J"] == pytest.approx(0.2)  # not b, the held-out winner
    assert p["evidence"] == "official"
    assert p["J_ff_matched"] == pytest.approx(0.1) and p["premium_vs_ff"] == pytest.approx(2.0)


def test_audit_b1_spot_candidate_never_borrows_failure_free_runs(tmp_path):
    """Only spot-free candidates' failure-free runs stand in for failure-mode runs: a spot
    candidate whose held-out failure runs are all missing is incomplete, not its failure-free J."""
    rows, plan = _two_cand(tmp_path, drop={("a", 2), ("a", 3)})
    env = C.f1_envelope(ctx_of(rows, plan))
    p = env[(env["cell"] == "E10") & (env["spot_class"] == "1")].iloc[0]
    assert p["chosen"] == "a" and math.isnan(p["J"]) and p["n_heldout"] == 0


def test_audit_b1_regret_needs_complete_matched_heldout(tmp_path):
    """c_F's held-out rep 3 timed out: regret is undefined and labelled, not computed on rep 2."""
    rows, plan = _two_cand(tmp_path, drop={("b", 3)})
    # Make b c_F (cheaper on selection under failures) so its missing held-out rep matters.
    for r in rows:
        if r["mode"] == "long_horizon" and r["meta_candidate_key"] == "b" and r["rep"] < N_SEL:
            r["cost"] = 110.0
    reg, _ = C.regret(ctx_of(rows, plan))
    r = reg.set_index("cell").loc["E10"]
    assert (r["c_A"], r["c_F"]) == ("a", "b")
    assert math.isnan(r["regret_value"])
    assert r["evidence"] == "exploratory" and "held-out" in r["evidence_reason"]


def test_audit_b1_brief_is_labelled_exploratory():
    import ast

    src = (Path(__file__).resolve().parents[1] / "research/f1f2_v3_brief/phase2.py").read_text()
    mod = ast.parse(src)
    consts = {t.id: n.value.value for n in mod.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
              for t in n.targets if isinstance(t, ast.Name)}
    assert consts.get("EVIDENCE") == "exploratory" and "EXPLORATORY" in (ast.get_docstring(mod) or "")
    assert src.count('"evidence"') >= 1 or src.count("evidence=") >= 1  # written into its CSV outputs


# ---------------------------------------------------------------- blocker 2: q_min from the plan
def test_audit_b2_q_min_resolved_from_plan_and_override_recorded(tmp_path):
    rows, plan = _two_cand(tmp_path)
    led = tmp_path / "ledger.parquet"
    pd.DataFrame(rows).to_parquet(led)
    ctx = build_context([led], slo=SLO, plan_dir=plan, resamples=50)
    assert ctx.q_min == 0.95, "the documented command (no --q-min) must use the plan's floor, not 0.99"
    assert ctx.q_min_info["q_min_override"] is False and "sizing.json" in ctx.q_min_info["q_min_source"]
    ctx = build_context([led], slo=SLO, plan_dir=plan, resamples=50, q_min=0.99)
    assert ctx.q_min == 0.99 and ctx.q_min_info["q_min_override"] is True and ctx.q_min_info["q_min_plan"] == 0.95


def test_audit_b2_q_min_prefers_the_hash_checked_spec(tmp_path):
    from analysis.coverage import resolve_q_min

    spec = tmp_path / "v3.toml"
    spec.write_text("[timeouts]\nq_min = 0.9\n")
    plan = write_plan(tmp_path / "plan", [], [E10], {"a": cand_attrs()}, sizing_q=0.95, spec=spec)
    q = resolve_q_min(plan, None)
    assert q.value == 0.9 and "spec" in q.source
    spec.write_text("[timeouts]\nq_min = 0.5\n")  # edited after planning: hash mismatch -> sizing.json
    assert resolve_q_min(plan, None).value == 0.95


# ---------------------------------------------------------------- blocker 3: planned universe
def _universe_case(tmp_path):
    """x: headline-only (scope = headline), cheapest failure-free, planned at E10 only.
    od: all on-demand, failure-free rows only; cheapest at E3 under failures."""
    ff = {"x": 90.0, "a": 100.0, "b": 110.0, "od": 200.0}
    lh = {"E3": {"a": 250.0, "b": 260.0}, "E10": {"a": 300.0, "b": 260.0, "x": 280.0}}
    rows = [lrow(c, r, "failure_free", v, "FF", aggregated_spot_fraction=0.0 if c == "od" else 1.0)
            for c, v in ff.items() for r in REPS]
    rows += [lrow(c, r, "long_horizon", v, cell, {"E3": 3.0, "E10": 10.0}[cell], "FF")
             for cell, cs in lh.items() for c, v in cs.items() for r in REPS]
    runs = [("failure_free", "FF", c, r) for c in ff for r in REPS]
    runs += [("long_horizon", cell, c, r) for cell, cs in lh.items() for c in cs for r in REPS]
    attrs = {"x": cand_attrs(scope="headline"), "a": cand_attrs(), "b": cand_attrs(), "od": cand_attrs(spot=0.0)}
    return rows, write_plan(tmp_path / "plan", runs, [E3, E10], attrs, sizing_q=0.95)


def test_audit_b3_out_of_scope_never_c_A_and_all_on_demand_in_universe(tmp_path):
    rows, plan = _universe_case(tmp_path)
    reg, _ = C.regret(ctx_of(rows, plan))
    r = reg.set_index("cell")
    # E3 (off-headline): the headline-only x is not in the universe; od (spot-free) is.
    assert r.loc["E3", "c_A"] == "a", "an out-of-scope headline-only candidate must not be c_A"
    assert r.loc["E3", "c_F"] == "od", "the paired all-on-demand rows belong to the failure cell's universe"
    assert r.loc["E3", "universe_n"] == 3 and r.loc["E3", "evidence"] == "official"
    # E10 (headline): x is in scope.
    assert r.loc["E10", "c_A"] == "x" and r.loc["E10", "c_F"] == "od" and r.loc["E10", "universe_n"] == 4


def test_audit_b3_ties_go_to_the_lowest_key_and_are_reported(tmp_path):
    from analysis.coverage import PlanIndex

    rows, plan = _universe_case(tmp_path)
    for r in rows:
        if r["meta_candidate_key"] == "b" and r["mode"] == "failure_free":
            r["cost"] = 100.0  # ties a failure-free
    res = E.regret(pd.DataFrame(rows), "E3", SLO, 0.95, plan=PlanIndex.load(plan), resamples=50)
    assert res.c_A == "a" and res.ties_A == ["a", "b"] and any("tie" in n for n in res.notes)


# ---------------------------------------------------------------- blocker 4: Pareto fronts
def test_audit_b4_pareto_excludes_incomplete_and_seed_mismatched(tmp_path):
    """b is cheapest but one planned held-out rep timed out (no row); c's rep 3 carries another
    seed. Neither is ranked on its surviving reps; both are listed with the reason."""
    lh = {"a": 200.0, "b": 100.0, "c": 150.0}
    rows = [lrow(c, r, "long_horizon", v, "E10", 10.0, "FF", ttft=0.5 if c != "a" else 0.4,
                 rep_seed="other" if (c, r) == ("c", 3) else f"s{r}")
            for c, v in lh.items() for r in REPS if (c, r) != ("b", 3)]
    runs = [("long_horizon", "E10", c, r) for c in lh for r in REPS]
    plan = write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs() for c in lh}, sizing_q=0.95)
    t = C.pareto_cell(ctx_of(rows, plan), "E10").set_index("cand")
    assert not t.loc["b", "pareto"] and "rep 3: missing" in t.loc["b", "excluded_reason"]
    assert not t.loc["c", "pareto"] and "seed" in t.loc["c", "excluded_reason"]
    assert t.loc["a", "pareto"]


def test_audit_b4_pooled_table_never_ranks_survivors(tmp_path):
    rows = [lrow(c, r, "long_horizon", v, "E10", 10.0, "FF") for c, v in (("a", 200.0), ("b", 100.0))
            for r in REPS if (c, r) != ("b", 3)]
    runs = [("long_horizon", "E10", c, r) for c in "ab" for r in REPS]
    from analysis.coverage import PlanIndex

    plan = PlanIndex.load(write_plan(tmp_path / "plan", runs, [E10], {c: cand_attrs() for c in "ab"}))
    t = E.pooled_table(pd.DataFrame(rows), "E10", SLO, plan=plan).set_index("meta_candidate_key")
    assert not t.loc["b", "complete"] and math.isnan(t.loc["b", "J"]) and "missing" in t.loc["b", "excluded_reason"]
    assert t.loc["a", "complete"] and t.loc["a", "J"] == pytest.approx(0.2)


# ---------------------------------------------------------------- blocker 5: recovery attribution
def _instances(causal=True):
    """Victim 1 (noticed 0, killed 200, replaced at 500) and victim 4 (noticed 50, killed 300)
    whose standby 9 was promoted for it at 185 s, 115 s before its kill (run 00a6f4735c8430ad)."""
    inst = [
        {"id": 1, "standby": False, "end_kind": "provider_kill", "ready_s": 10.0, "noticed_s": 0.0, "ended_s": 200.0},
        {"id": 4, "standby": False, "end_kind": "provider_kill", "ready_s": 10.0, "noticed_s": 50.0, "ended_s": 300.0},
        {"id": 7, "standby": False, "cause_instance": 1, "ready_s": 500.0, "ended_s": None},
        {"id": 9, "standby": True, "ready_s": 20.0, "promoted_s": 185.0, "ended_s": None},
    ]
    if causal:
        for i in inst:
            i["promote_cause_instance"] = 4 if i["id"] == 9 else None
    return inst


def test_audit_b5_promotion_follows_the_recorded_cause():
    cl = {c["t_kill_s"]: c for c in R.clusters_from_instances(_instances())}
    v4 = cl[300.0]
    assert not v4["censored"] and v4["recovery_s"] == pytest.approx(-115.0)
    assert v4["victims"][0]["via"] == "promotion" and v4["promotion_attribution"] == "causal"
    assert cl[200.0]["recovery_s"] == pytest.approx(300.0)  # victim 1: its own replacement


def test_audit_b5_legacy_records_fall_back_to_time_pairing_labelled():
    cl = {c["t_kill_s"]: c for c in R.clusters_from_instances(_instances(causal=False))}
    assert cl[200.0]["recovery_s"] == pytest.approx(-15.0) and cl[300.0]["censored"]
    assert {c["promotion_attribution"] for c in cl.values()} == {"timestamp (legacy records)"}


# ---------------------------------------------------------------- should-fix: F3 pairing, uncovered mass
def _ec_ctx(tmp_path, reverse=False):
    rows = [lrow("a", 0, "event_conditioned", 100.0, "ECB", 0.0, split="selection", pair_id="p0", arm="base", k=1),
            lrow("a", 0, "event_conditioned", 120.0, "EC3", 3.0, split="selection", pair_id="p0", arm="event", k=1),
            lrow("a", 0, "event_conditioned", 70.0, "EC10", 10.0, split="selection", pair_id="p0", arm="event", k=1)]
    if reverse:
        rows = rows[::-1]
    cells = [dict(E3, ec_cell="EC3", ec_base_cell="ECB"), dict(E10, ec_cell="EC10", ec_base_cell="ECB")]
    plan = write_plan(tmp_path / ("plan_r" if reverse else "plan"), [], cells, {"a": cand_attrs()})
    return ctx_of(rows, plan)


def test_audit_f3_each_event_paired_within_its_cell(tmp_path):
    for rev in (False, True):
        p = C.pairs(_ec_ctx(tmp_path, reverse=rev))
        assert len(p) == 2, "both hazard cells' events are kept"
        assert dict(zip(p["cell"], p["dC"])) == {"EC3": pytest.approx(20.0), "EC10": pytest.approx(-30.0)}


def test_audit_first_order_uncovered_mass_has_no_direction():
    """A refund event (ΔC < 0) lowers $/SLO unit: omitted mass is not a lower bound."""
    ff = pd.DataFrame([lrow("a", r, "failure_free", 100.0, "FF") for r in REPS])
    pairs = []
    for j in range(4):
        pairs.append({"pair_id": j, "arm": "base", "k": 2, "cost": 50.0, f"n_slo__{SLO}": 500})
        pairs.append({"pair_id": j, "arm": "event", "k": 2, "cost": 30.0, f"n_slo__{SLO}": 500})
    pairs = pd.DataFrame(pairs)
    covered = E.first_order(ff, pairs, {2: 1e-5}, SLO, resamples=20)
    omitted = E.first_order(ff, pairs.iloc[:0], {2: 1e-5}, SLO, resamples=20)
    assert covered.J.value < omitted.J.value, "including the event lowers J: the omission is no lower bound"
    assert not hasattr(omitted, "lower_bound") and hasattr(omitted, "uncovered")


# ---------------------------------------------------------------- should-fix: precision variants
def test_audit_variant_partition_keeps_fp8_out_of_bf16(tmp_path):
    """A cheaper FP8 candidate never becomes the BF16 c_A / c_F / envelope point."""
    from analysis.__main__ import variant_parts

    rows = []
    for c, v, ffc, lhc in (("a", "", 100.0, 160.0), ("b", "", 110.0, 125.0), ("f", "fp8", 50.0, 60.0)):
        rows += [lrow(c, r, "failure_free", ffc, "FF", variant=v) for r in REPS]
        rows += [lrow(c, r, "long_horizon", lhc, "E10", 10.0, "FF", variant=v) for r in REPS]
    parts = variant_parts(ctx_of(rows), tmp_path / "out")
    assert [p[1].name for p in parts] == ["variant-default", "variant-fp8"]
    bf = parts[0][0]
    reg, _ = C.regret(bf)
    r = reg.set_index("cell").loc["E10"]
    assert (r["c_A"], r["c_F"]) == ("a", "b")
    assert "f" not in set(C.f1_envelope(bf)["chosen"].dropna())
