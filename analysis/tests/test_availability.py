"""P3 analysis tests (docs/design/availability.md §6.3–6.4): paired contrasts, completeness against
the planned grid, selector and arm outcomes, P1 / P2 / F-Q / F-B, tiers, the trigger OR, the
extension rule with a frozen selection, the event-stream check, the early/late split,
spot-degraded marks and the report section. Synthetic experiments: `avail_synth`."""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest

from analysis import avail_grid as AG
from analysis import avail_report as REP
from analysis import avail_rules as R
from analysis.stats import Estimate, contrast_log_ratio_ci, paired_diff_ci, paired_log_ratio_ci
from analysis.tests import avail_synth as T
from analysis.tests.avail_synth import HO, SEL

M = math.log(1.05)


# ------------------------------------------------------------------------------ paired contrasts
def test_paired_log_ratio_matches_hand_computation():
    Ca, Na = np.array([10.0, 12.0, 11.0]), np.array([100.0, 98.0, 101.0])
    Cb, Nb = np.array([9.0, 10.0, 10.5]), np.array([99.0, 100.0, 100.0])
    e = paired_log_ratio_ci(Ca, Na, Cb, Nb)
    L = math.log(Ca.sum() / Na.sum()) - math.log(Cb.sum() / Nb.sum())
    z = (Ca / Ca.mean() - Na / Na.mean()) - (Cb / Cb.mean() - Nb / Nb.mean())
    se = z.std(ddof=1) / math.sqrt(3)
    from scipy import stats

    t = stats.t.ppf(0.95, 2)
    assert e.value == pytest.approx(L) and e.n == 3
    assert (e.lo, e.hi) == pytest.approx((L - t * se, L + t * se))


def test_paired_q_difference_matches_hand_computation():
    Na, Ma, Nb, Mb = (np.array(x, float) for x in ([95, 97, 96], [100, 100, 100], [90, 99, 93], [100, 100, 100]))
    e = paired_diff_ci(Na, Ma, Nb, Mb)
    qa, qb = Na.sum() / Ma.sum(), Nb.sum() / Mb.sum()
    z = (Na - qa * Ma) / Ma.mean() - (Nb - qb * Mb) / Mb.mean()
    from scipy import stats

    hw = stats.t.ppf(0.95, 2) * z.std(ddof=1) / math.sqrt(3)
    assert e.value == pytest.approx(qa - qb) and (e.lo, e.hi) == pytest.approx((qa - qb - hw, qa - qb + hw))


def test_n1_returns_point_estimate_with_nan_bounds():
    e = paired_log_ratio_ci([12.0], [100.0], [10.0], [100.0])
    assert e.value == pytest.approx(math.log(1.2)) and e.n == 1 and math.isnan(e.lo) and math.isnan(e.hi)
    d = paired_diff_ci([95.0], [100.0], [90.0], [100.0])
    assert d.value == pytest.approx(0.05) and math.isnan(d.lo) and math.isnan(d.hi)
    assert R.tier(e) == "undefined (n = 1)"


def test_four_arm_contrast_sums_signed_terms_and_repeated_arms_cancel():
    C, N = [1.0, 2.0, 3.0], [1.0, 1.0, 2.0]
    e = contrast_log_ratio_ci([(+1, C, N), (-1, C, N), (-1, [2, 2, 2], [1, 1, 1]), (+1, [2, 2, 2], [1, 1, 1])])
    assert e.value == pytest.approx(0.0) and e.lo == pytest.approx(0.0) and e.hi == pytest.approx(0.0)
    inf = paired_log_ratio_ci([1.0, 1.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0])
    assert math.isinf(inf.value) and math.isnan(inf.lo)


# ------------------------------------------------------------------------------ tiers
@pytest.mark.parametrize("est,want", [
    (Estimate(0.10, 0.06, 0.14, 6, ""), "material"),
    (Estimate(-0.10, -0.14, -0.06, 6, ""), "material"),
    (Estimate(0.06, 0.01, 0.11, 6, ""), "nonzero, estimated ≥ 5%"),
    (Estimate(-0.06, -0.11, -0.01, 6, ""), "nonzero, estimated ≥ 5%"),
    (Estimate(M, M, M, 6, ""), "nonzero, estimated ≥ 5%"),  # |point| ≥ m inclusive; CI not beyond ±m
    (Estimate(0.06, -0.01, 0.13, 6, ""), "not material"),
    (Estimate(0.02, 0.01, 0.03, 6, ""), "not material"),
    (Estimate(0.10, math.nan, math.nan, 10, ""), "undefined (n = 10)"),
])
def test_tier_wording(est, want):
    assert R.tier(est) == want
    assert R.tier_fires(want) == (want in ("material", "nonzero, estimated ≥ 5%"))


# ------------------------------------------------------------------------------ arm classes
def test_classify_values_rules_3_to_6_and_exact_095():
    z = np.zeros(6)
    assert R.classify_values(z, z, z + 1, 0.95, 0.9)[0] == "zero_units"
    m = np.full(6, 1000.0)
    assert R.classify_values(z, m, m, 0.95, 0.9)[:2] == ("heldout_infeasible", "ΣN = 0 (J = ∞)")
    assert R.classify_values(np.full(6, 800.0), m, m, 0.95, 0.9)[0] == "heldout_infeasible"
    assert R.classify_values(np.full(6, 990.0), m, m, 0.95, 0.9)[0] == "feasible"
    assert R.classify_values(np.array([900, 1000, 920, 990, 940, 1000.0]), m, m, 0.95, 0.9)[0] == "feasibility_unresolved"
    assert R.classify_values(np.array([990.0]), np.array([1000.0]), np.array([1.0]), 0.95, 0.9)[0] == \
        "feasibility_unresolved"  # n = 1: undefined interval
    # Q ≡ 0.95: lower bound = 0.95 is feasible (inclusive), upper = 0.95 is not infeasible (strict).
    cls, _, q, _ = R.classify_values(np.full(6, 95.0), np.full(6, 100.0), np.full(6, 1.0), 0.95, 0.9)
    assert q.lo == 0.95 and q.hi == 0.95 and cls == "feasible"


def _arm_classes(tmp_path):
    e = T.Exp()
    e.ff("F")
    e.arm("F", "V1", 10.0, "feasible")
    e.arm("Mi", "V1", 10.0, "feasible", reps=SEL + HO[1:])
    e.add("Mi", "V1", 10.0, 3, state="missing")
    e.arm("Mx", "V1", 10.0, "feasible", reps=SEL + HO[2:])  # missing and infeasible: rule 1 first
    e.add("Mx", "V1", 10.0, 3, state="error")
    e.add("Mx", "V1", 10.0, 4, state="completed_infeasible")
    e.arm("I2", "V1", 10.0, "feasible", reps=SEL + HO[1:])
    e.add("I2", "V1", 10.0, 3, state="completed_infeasible")
    e.ff("G", reps=SEL)
    e.add("G", "ff", 0.0, 3, mode="failure_free", state="completed_infeasible")
    e.arm("G", "V1", 10.0, "feasible", reps=SEL)
    for r in HO:  # never run: the runner skips them (gated)
        e.add("G", "V1", 10.0, r, state="missing")
    e.arm("Z", "V1", 10.0, "zero")
    e.arm("N0", "V1", 10.0, "nslo0")
    e.arm("I4", "V1", 10.0, "infeasible")
    e.arm("U", "V1", 10.0, "unresolved")
    e.arm("One", "V1", 10.0, "feasible", reps=SEL + (3,))
    e.arm("Uns", "V1", 10.0, state="unsupported")
    g = e.grid(tmp_path)
    x = R._Ctx(g, R.Config())
    return {c: x.arm(c, "V1", 10.0) for c in ("F", "Mi", "Mx", "I2", "G", "Z", "N0", "I4", "U", "One", "Uns")}, g


def test_arm_outcomes_every_class(tmp_path):
    a, g = _arm_classes(tmp_path)
    want = {"F": "feasible", "Mi": "missing", "Mx": "missing", "I2": "heldout_infeasible",
            "G": "heldout_infeasible", "Z": "zero_units", "N0": "heldout_infeasible",
            "I4": "heldout_infeasible", "U": "feasibility_unresolved", "One": "feasibility_unresolved",
            "Uns": "unsupported"}
    assert {c: x.cls for c, x in a.items()} == want
    assert a["I2"].reason.startswith("completed_infeasible") and not a["I2"].data  # skipped rows never pooled
    assert "gate" in a["G"].reason
    assert (g.loc[(g["candidate"] == "G") & (g["mode"] == "long_horizon") & (g["split"] == "heldout"), "state"]
            == "completed_infeasible").all()


# ------------------------------------------------------------------------------ completeness
def test_plan_dedup_latest_index_and_states(tmp_path):
    e = T.Exp()
    e.arm("A", "V0", 10.0)
    e.add("A", "V1", 10.0, 3, index=["ok"], state="error")  # latest entry wins: error → missing
    e.add("A", "V1", 10.0, 4, index=["error"])  # error then ok → ok
    e.add("A", "V1", 10.0, 9, ext=True)
    dirs, runs, led = e.write(tmp_path, ext_dir=True)
    plan = AG.load_plan_lines(dirs)
    assert len(plan) == len(e.units)  # base lines repeated in the extension plan are deduplicated
    units = AG.build_units(plan, AG.read_latest_index(runs), describe=T.describe, fleet_class=T.fleet_class_by_sf)
    st = dict(zip(units["key"], units["state"]))
    assert st["long_horizon:A:V1:10:3"] == "missing" and st["long_horizon:A:V1:10:4"] == "ok"
    assert st["long_horizon:A:V1:10:9"] == "ok"
    # A conflicting duplicate raises.
    bad = tmp_path / "bad"
    bad.mkdir()
    line = json.loads((dirs[0] / "plan.jsonl").read_text().splitlines()[0])
    line["meta"]["rep"] = 99
    (bad / "plan.jsonl").write_text(json.dumps(line) + "\n")
    with pytest.raises(AG.PlanConflict):
        AG.load_plan_lines([dirs[0], bad])


def test_ff_siblings_inherit_state_and_values(tmp_path):
    e = T.Exp()
    sib = [{"candidate_key": "S", "table": {"aggregated": {"replicas": 4, "spot_fraction": 0.5}}, "price": 2.0}]
    e.ff("R", reps=SEL, siblings=sib)
    e.add("R", "ff", 0.0, 3, mode="failure_free", state="completed_infeasible", siblings=sib)
    g = e.grid(tmp_path)
    s = g[g["candidate"] == "S"].set_index("rep")
    assert list(s["key"])[:1] == ["failure_free:R:ff:0:0+rebill:S"]
    assert s.loc[3, "state"] == "completed_infeasible" and (s.loc[list(SEL), "state"] == "ok").all()
    assert s.loc[0, "C"] == pytest.approx(2 * g.set_index("key").loc["failure_free:R:ff:0:0", "C"])
    assert s.loc[0, "fleet_class"] == "spot_fraction_0.5" and s.loc[0, "spot_by_role"] == {"aggregated": 0.5}


def test_ok_unit_without_ledger_row_raises(tmp_path):
    e = T.Exp()
    e.arm("A", "V0", 10.0, reps=(0,))
    dirs, runs, led = e.write(tmp_path)
    units = AG.build_units(AG.load_plan_lines(dirs), AG.read_latest_index(runs), describe=T.describe,
                           fleet_class=T.fleet_class_by_sf)
    with pytest.raises(KeyError):
        AG.attach_values(units, led.iloc[0:0])


def test_describe_from_config_variants(tmp_path):
    base = {"candidate": {"aggregated": {"replicas": 4, "spot_fraction": 0.5}},
            "environment": {"h_per_instance_day": 10.0, "availability": "windowed",
                            "unavailable": {"params": "/p.json", "scale": 1.0}}}
    d = AG.describe_from_config(base, {"mode": "long_horizon"})
    assert d == {"variant": "V1", "h": 10.0, "spot_fraction": 0.5, "spot_by_role": {"aggregated": 0.5}}
    v = lambda cfg, mode="long_horizon": AG.describe_from_config(cfg, {"mode": mode})["variant"]  # noqa: E731
    assert v({"environment": {"availability": "always"}}) == "V0"
    assert v({"environment": {"availability": "windowed", "unavailable": {"params": "x", "scale": 0.5}}}) == "V0.5"
    assert v(dict(base, environment=dict(base["environment"], launch={"on_demand": {"in_spot_window": {"p_available": 0.0}}}))) == "V1-od"
    assert v(dict(base, policy={"rebalance_cooldown_s": 900.0})) == "V1-cd900"
    assert v(dict(base, policy={"od_fallback": False})) == "V1-nofb"
    assert v(base, "failure_free") == "ff"
    # The default path reads the plan's run TOML.
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "k.toml").write_text('[environment]\navailability = "always"\nh_per_instance_day = 3.0\n'
                                              '[candidate.aggregated]\nreplicas = 2\nspot_fraction = 1.0\n')
    line = {"planner_key": "k", "status": "planned", "toml": "runs/k.toml", "_plan_dir": str(tmp_path),
            "meta": {"mode": "long_horizon", "rep": 3, "split": "heldout", "candidate_key": "A", "cell": "c",
                     "ff_cell": "f"}}
    with pytest.raises(FileNotFoundError):  # no candidates.parquet, no mapping: no share-based guess
        AG.build_units({"k": line}, {"k": {"status": "ok"}})
    pd.DataFrame([{"candidate_key": "A", "fleet_n": 2, "aggregated_spot_count": 2, "n_min_interactive": 2}]
                 ).to_parquet(tmp_path / "candidates.parquet")
    u = AG.build_units({"k": line}, {"k": {"status": "ok"}})
    assert (u.loc[0, "variant"], u.loc[0, "h"], u.loc[0, "fleet_class"]) == ("V0", 3.0, "full_spot")
    # An explicit mapping must cover every candidate.
    with pytest.raises(AG.FleetClassError):
        AG.build_units({"k": line}, {"k": {"status": "ok"}}, fleet_class={"B": "full_spot"})


# --- review C1: fleet class from the integer spot count, never the share
def test_fleet_class_from_candidates_g7e_spot_fraction_half():
    # g7e.24xlarge TP4: N = 17, N_min = 16. spot_fraction 0.5 realizes 9/17 = 0.529 (round half away).
    df = pd.DataFrame([
        {"candidate_key": "g-full", "fleet_n": 17, "aggregated_spot_count": 17, "n_min_interactive": 16},
        {"candidate_key": "g-odb", "fleet_n": 17, "aggregated_spot_count": 1, "n_min_interactive": 16},
        {"candidate_key": "g-half", "fleet_n": 17, "aggregated_spot_count": 9, "n_min_interactive": 16},
        {"candidate_key": "g-od", "fleet_n": 16, "aggregated_spot_count": 0, "n_min_interactive": 16},
        {"candidate_key": "p-half", "fleet_n": 4, "aggregated_spot_count": 2, "n_min_interactive": 3},
    ])
    fc = AG.fleet_classes_from_candidates(df)
    assert fc == {"g-full": "full_spot", "g-odb": "on_demand_base", "g-half": "spot_fraction_0.5",
                  "g-od": "on_demand", "p-half": "spot_fraction_0.5"}
    # Ambiguous: N = 4, N_min = 2 → on_demand_base spot = 2 = round(0.5·4).
    amb = pd.DataFrame([{"candidate_key": "x", "fleet_n": 4, "aggregated_spot_count": 2, "n_min_interactive": 2}])
    with pytest.raises(AG.FleetClassError):
        AG.fleet_classes_from_candidates(amb)
    # Unmatched count raises too (no "anything else is on_demand_base" fallback).
    un = pd.DataFrame([{"candidate_key": "y", "fleet_n": 17, "aggregated_spot_count": 5, "n_min_interactive": 16}])
    with pytest.raises(AG.FleetClassError):
        AG.fleet_classes_from_candidates(un)
    # P/D rows have no aggregated count: explicit mapping required.
    pdr = pd.DataFrame([{"candidate_key": "z", "fleet_n": 1, "prefill_spot_count": 1, "decode_spot_count": 1}])
    with pytest.raises(AG.FleetClassError):
        AG.fleet_classes_from_candidates(pdr)


# --- review C2: the V0-kill bridge is its own variant
def test_variant_v0_kill_bridge():
    v = lambda cfg: AG.describe_from_config(cfg, {"mode": "long_horizon"})["variant"]  # noqa: E731
    env0 = {"availability": "always"}
    assert v({"environment": env0, "candidate": {"policy": "overprovision_fallback", "replace_at": "notice"}}) == "V0"
    assert v({"environment": env0, "candidate": {"policy": "overprovision_fallback", "replace_at": "kill"}}) == "V0-kill"
    assert v({"environment": env0, "candidate": {"policy": "overprovision_fallback"}}) == "V0-kill"  # legacy OPF
    assert v({"environment": env0, "candidate": {"policy": "drain"}}) == "V0"
    with pytest.raises(ValueError):
        v({"environment": env0, "candidate": {"policy": "overprovision_fallback", "replace_at": "never"}})


# --- review minor 3: P/D candidates have no single spot fraction
def test_spot_fraction_single_role_only():
    pdc = {"candidate": {"prefill": {"replicas": 8, "spot_fraction": 1.0}, "decode": {"replicas": 2, "spot_fraction": 0.5}}}
    d = AG.describe_from_config(pdc, {"mode": "long_horizon"})
    assert d["spot_fraction"] is None and d["spot_by_role"] == {"prefill": 1.0, "decode": 0.5}


# ------------------------------------------------------------------------------ selectors
def test_selector_outcomes_and_eligibility(tmp_path):
    e = T.Exp()
    e.ff("A", cost=80.0)
    e.ff("B", cost=80.0)  # tie with A: key order
    e.ff("U", reps=SEL[:1], cost=10.0)
    e.add("U", "ff", 0.0, 1, mode="failure_free", state="completed_infeasible")  # infeasible(unstable)
    e.add("U", "ff", 0.0, 2, mode="failure_free", state="missing")  # ineligible: not incomplete
    for c in ("A", "B", "U"):
        e.arm(c, "V0", 10.0)
    e.arm("X", "V0", 10.0, cost=1.0)
    e.arm("X", "V1", 10.0, cost=1.0, reps=HO)
    e.add("X", "V1", 10.0, 0, state="unsupported")  # unsupported in V1 removes X from every variant
    e.arm("A", "V1", 10.0, reps=SEL[:2])
    e.add("A", "V1", 10.0, 2, state="missing")  # eligible candidate missing a selection run
    e.arm("B", "V1", 10.0)
    g = e.grid(tmp_path)
    x = R._Ctx(g, R.Config())
    sA = x.selector("c_A", "failure_free", None, 10.0, ["A", "B", "U"])
    assert sA.outcome() == ("chosen", "A") and sA.ineligible == ["U"] and not sA.missing
    s0 = x.selector("v0", "long_horizon", "V0", 10.0, None)
    assert s0.removed == ["X"] and s0.outcome() == ("chosen", "A")  # X (cheapest) removed in V0 too
    s1 = x.selector("v1", "long_horizon", "V1", 10.0, None)
    assert s1.outcome() == ("incomplete", None) and s1.missing == ["A"]
    e2 = T.Exp()
    e2.arm("A", "V0", 10.0, kind="infeasible")
    e2.arm("B", "V0", 10.0, kind="nslo0")
    sn = R._Ctx(e2.grid(tmp_path / "n"), R.Config()).selector("n", "long_horizon", "V0", 10.0, None)
    assert sn.outcome() == ("none", None) and sn.eligible == ["A", "B"]


# ------------------------------------------------------------------------------ P1 / P2 / trigger
def test_standard_p1_p2_trigger_and_report(tmp_path):
    e = T.standard(hs=(3.0, 10.0, 30.0))
    res = R.analyze(e.grid(tmp_path))
    p1 = res["P1"]
    assert p1["status"] == "evaluated" and p1["tier"] == "material" and p1["fired"]
    assert p1["estimate"]["value"] == pytest.approx(math.log(1.1)) and p1["reps"] == list(HO)
    assert res["P2"]["status"] == "evaluated" and res["P2"]["estimate"]["value"] == pytest.approx(0.0)
    assert not res["P2"]["fired"]  # c_A = c_F,V0 = c_F,V1: the four arms cancel
    assert res["F-Q"]["status"] == "not_fired"
    assert res["trigger"]["v4"] and "P1" in res["trigger"]["fired"]
    assert "no joint error rate" in res["trigger"]["note"]
    assert res["event_stream"]["checked"] == 3 * 2 * 3 * 9 and not res["event_stream"]["unchecked"]
    assert not res["extension"]["extend"]
    assert res["horizon"]["computed"] and not res["horizon"]["horizon_sensitive"]
    assert set(res["secondary"]["P1_by_variant"]) == set()
    json.dumps(res, default=str)
    md = REP.render(res)
    for s in ("finite-horizon pilot", "tier **material**", "v4 trigger: yes", "no joint error rate",
              "vLLM 0.32-class", "Early/late diagnostic", "Sub-window cost residuals"):
        assert s in md


def test_p1_incomplete_and_not_evaluated(tmp_path):
    e = T.standard()
    e.units = [u for u in e.units if not (u["cand"] == "B" and u["variant"] == "V1" and u["rep"] == 0)]
    e.add("B", "V1", 10.0, 0, state="missing", cost=132.0, sf=0.2)
    res = R.analyze(e.grid(tmp_path / "a"))
    assert res["P1"]["status"] == "incomplete" and not res["P1"]["fired"]
    assert res["trigger"]["statuses"]["P1"] == "incomplete"
    e = T.standard()
    for u in e.units:
        if u["cand"] == "A" and u["variant"] == "V1" and u["rep"] in HO:
            u.update(T.vals("unresolved", u["rep"], 110.0))
    res = R.analyze(e.grid(tmp_path / "b"))
    assert res["P1"]["status"] == "not_evaluated" and res["P1"]["arms"]["V1"] == "feasibility_unresolved"


def test_secondary_variants_never_trigger(tmp_path):
    e = T.standard(v1_cost=100.0)
    for c, sf, k in (("A", 1.0, 1.0), ("B", 0.2, 1.2), ("C", 0.5, 1.4)):
        e.arm(c, "V2", 10.0, cost=300.0 * k, sf=sf)
    res = R.analyze(e.grid(tmp_path))
    assert res["secondary"]["P1_by_variant"]["V2"]["tier"] == "material"
    assert not res["secondary"]["P1_by_variant"]["V2"]["fired"] and not res["P1"]["fired"]
    pc = {(r["candidate"], r["variant"]): r for r in res["secondary"]["per_candidate"]}
    assert pc[("A", "V2")]["dJ"]["value"] == pytest.approx(math.log(3.0))


# ------------------------------------------------------------------------------ F-Q
RECIPES = ("feasible", "missing", "infeasible_r2", "infeasible_r4", "zero", "unresolved")
ARM_OF = {"feasible": "feasible", "missing": "missing", "infeasible_r2": "heldout_infeasible",
          "infeasible_r4": "heldout_infeasible", "zero": "zero_units", "unresolved": "feasibility_unresolved"}


def _recipe(e: T.Exp, cand: str, variant: str, recipe: str, cost: float = 100.0, h: float = 10.0, sf: float = 1.0):
    e.arm(cand, variant, h, cost=cost, sf=sf, reps=SEL)
    for r in HO:
        if recipe in ("missing", "infeasible_r2") and r == 3:
            e.add(cand, variant, h, r, state="missing" if recipe == "missing" else "completed_infeasible", sf=sf)
        else:
            kind = {"infeasible_r4": "infeasible", "zero": "zero", "unresolved": "unresolved"}.get(recipe, "feasible")
            e.add(cand, variant, h, r, kind=kind, cost=cost, sf=sf)


@pytest.mark.parametrize("r0,r1", list(itertools.product(RECIPES, RECIPES)))
def test_fq_every_class_combination(tmp_path, r0, r1):
    e = T.Exp()
    e.ff("A")
    _recipe(e, "A", "V0", r0)
    _recipe(e, "A", "V1", r1)
    res = R.analyze(e.grid(tmp_path))
    c0, c1 = ARM_OF[r0], ARM_OF[r1]
    fires = (c0 == "feasible" and c1 == "heldout_infeasible") or (c1 == "feasible" and c0 == "heldout_infeasible")
    want = "fired" if fires else ("incomplete" if "missing" in (c0, c1) else "not_fired")
    fq = res["F-Q"]
    assert fq["status"] == want and fq["fired"] == fires
    assert {(x["home"], x["home_class"], x["other_class"]) for x in fq["comparisons"]} == {("V0", c0, c1), ("V1", c1, c0)}
    # P1 is evaluated only on feasible arms; otherwise incomplete (missing) or not evaluated.
    p1 = res["P1"]["status"]
    assert p1 == ("evaluated" if c0 == c1 == "feasible" else ("incomplete" if "missing" in (c0, c1) else "not_evaluated"))
    assert res["trigger"]["v4"] == (fires or res["P1"]["fired"] or res["P2"]["fired"] or res["F-B"]["fired"])


def test_fq_incomplete_selector_does_not_override_and_none_is_reported(tmp_path):
    e = T.Exp()
    e.ff("A")
    e.ff("B", cost=90.0)
    _recipe(e, "A", "V0", "feasible")
    _recipe(e, "A", "V1", "infeasible_r4")
    e.arm("B", "V0", 10.0, cost=200.0)
    e.arm("B", "V1", 10.0, cost=200.0, reps=SEL[1:] + HO)
    e.add("B", "V1", 10.0, 0, state="missing")  # c_F,V1 incomplete
    res = R.analyze(e.grid(tmp_path / "a"))
    assert res["selection"]["c_F/V1@h=10"] == ["incomplete", None]
    assert res["F-Q"]["status"] == "fired"
    e = T.Exp()
    e.ff("A")
    _recipe(e, "A", "V0", "feasible")
    e.arm("A", "V1", 10.0, kind="infeasible")  # selection infeasible too: selector none
    res = R.analyze(e.grid(tmp_path / "b"))
    fq = res["F-Q"]
    assert "c_F/V1@h=10" in fq["selector_none"]
    assert fq["status"] == "fired"  # c_A / c_F,V0 = A: feasible V0, held-out infeasible V1
    assert {x["selector"]: x.get("status") for x in fq["comparisons"]}["c_F/V1@h=10"] == "none"


def test_decision_change_claim(tmp_path):
    e = T.Exp()
    e.ff("A")
    e.ff("B")
    e.arm("A", "V0", 10.0, cost=100.0)
    e.arm("B", "V0", 10.0, cost=120.0, sf=0.2)
    e.arm("A", "V1", 10.0, cost=160.0)
    e.arm("B", "V1", 10.0, cost=130.0, sf=0.2)
    res = R.analyze(e.grid(tmp_path))
    dc = res["decision_change"]
    assert dc["claimed"] and dc["tier"] == "material"
    assert dc["switching_cost"]["value"] == pytest.approx(math.log(160 / 130))


# ------------------------------------------------------------------------------ F-B
FB_RECIPES = {"cheaper": ("feasible", 100.0), "costlier": ("feasible", 300.0), "infeasible": ("infeasible_r4", 100.0),
              "unresolved": ("unresolved", 100.0)}


@pytest.mark.parametrize("k0,k1", list(itertools.product(FB_RECIPES, FB_RECIPES)))
def test_fb_every_class_combination(tmp_path, k0, k1):
    e = T.Exp()
    e.ff("A")
    e.ff("OD", cost=150.0, sf=0.0)
    _recipe(e, "A", "V0", FB_RECIPES[k0][0], cost=FB_RECIPES[k0][1])
    _recipe(e, "A", "V1", FB_RECIPES[k1][0], cost=FB_RECIPES[k1][1])
    res = R.analyze(e.grid(tmp_path))
    row = res["F-B"]["table"]["full_spot"]["10"]
    assert (row["V0"]["class"], row["V1"]["class"]) == (k0, k1)
    assert res["F-B"]["fired"] == (k0 != k1 and "unresolved" not in (k0, k1))


def test_fb_none_confirmation_comparator_and_non_monotone(tmp_path):
    e = T.Exp()
    e.ff("A")
    e.ff("OD", cost=150.0, sf=0.0)
    # h = 3: costlier; h = 10: cheaper; h = 30: costlier (non-monotone in h).
    for h, c in ((3.0, 300.0), (10.0, 100.0), (30.0, 300.0)):
        e.arm("A", "V0", h, cost=c)
        e.arm("A", "V1", h, cost=c)
    # A none selector confirmed on held-out (infeasible) vs one without confirmation.
    e.arm("B", "V0", 10.0, kind="infeasible", sf=0.2)
    e.arm("B", "V1", 10.0, kind="infeasible", sf=0.2, reps=SEL)
    e.arm("B", "V1", 10.0, sf=0.2, reps=HO)
    res = R.analyze(e.grid(tmp_path))
    fb = res["F-B"]
    t = fb["table"]
    assert [t["full_spot"][h]["V0"]["class"] for h in ("3", "10", "30")] == ["costlier", "cheaper", "costlier"]
    nm = {(x["sigma"], x["variant"]) for x in fb["non_monotone"]}
    assert ("full_spot", "V0") in nm and ("full_spot", "V1") in nm
    cr = [x for x in fb["crossings"] if x["sigma"] == "full_spot" and x["variant"] == "V0"]
    assert [(x["between_h"], x["from"], x["to"]) for x in cr] == [([3.0, 10.0], "costlier", "cheaper"),
                                                                   ([10.0, 30.0], "cheaper", "costlier")]
    ob = t["on_demand_base"]["10"]
    assert ob["V0"]["class"] == "infeasible" and "every eligible" in ob["V0"]["reason"]
    assert ob["V1"]["class"] == "unresolved" and "without held-out confirmation" in ob["V1"]["reason"]
    # No spot_fraction_0.5 candidate is planned at all: an empty universe fails closed (review M1).
    assert t["spot_fraction_0.5"]["10"]["V0"]["reason"] == "selector incomplete"
    assert fb["status"] == "incomplete"  # on_demand_base differs only as infeasible vs unresolved: no firing
    assert all(d["sigma"] != "on_demand_base" for d in fb["differences"])


def test_fb_class_with_no_eligible_candidate_is_unresolved(tmp_path):
    e = T.standard()
    for u in e.units:  # C (the only spot_fraction_0.5) has an infeasible V0 selection run → ineligible
        if u["cand"] == "C" and u["variant"] == "V0" and u["rep"] == 0:
            u["state"] = "completed_infeasible"
    d = R.analyze(e.grid(tmp_path))["F-B"]["table"]["spot_fraction_0.5"]["10"]["V0"]
    assert d["class"] == "unresolved" and not d["incomplete"]


def test_fb_comparator_must_be_feasible(tmp_path):
    e = T.Exp()
    e.ff("A")
    e.ff("OD", cost=150.0, sf=0.0, reps=SEL)
    for r in HO:
        e.add("OD", "ff", 0.0, r, kind="unresolved", cost=150.0, sf=0.0, mode="failure_free")
    e.arm("A", "V0", 10.0)
    e.arm("A", "V1", 10.0)
    d = R.analyze(e.grid(tmp_path))["F-B"]["table"]["full_spot"]["10"]["V0"]
    assert d["class"] == "unresolved" and d["reason"] == "comparator feasibility_unresolved"


# ------------------------------------------------------------------------------ extension
def _noisy(e: T.Exp, reps, ext=False):
    mult = {3: 1.0, 4: 1.4, 5: 0.8, 6: 1.35, 7: 0.85, 8: 1.3, 9: 1.1, 10: 1.12, 11: 1.08, 12: 1.1}
    for c, sf, k in (("A", 1.0, 1.0), ("B", 0.2, 1.2), ("C", 0.5, 1.4)):
        for r in reps:
            e.add(c, "V0", 10.0, r, cost=100.0 * k, sf=sf, ext=ext)
            e.add(c, "V1", 10.0, r, cost=110.0 * k * (mult[r] if r >= 3 else 1.0), sf=sf, ext=ext)


def test_extension_rule_then_recompute_with_frozen_selection(tmp_path):
    e = T.standard(hs=(3.0,))  # h = 3 for F-B (stays at n = 6)
    _noisy(e, SEL + HO)
    res = R.analyze(e.grid(tmp_path / "base"))
    p1 = res["P1"]
    assert p1["status"] == "evaluated" and p1["halfwidth"] > M
    assert res["extension"]["extend"] and "P1 CI half-width" in res["extension"]["reasons"][0]
    frozen = json.loads(json.dumps(res["selection"]))
    _noisy(e, (9, 10, 11, 12), ext=True)
    e.ff("OD", reps=(9, 10, 11, 12), cost=150.0, sf=0.0, ext=True)
    ext = R.analyze(e.grid(tmp_path / "ext", ext_dir=True), frozen=frozen)
    assert ext["extension_analysis"] and not ext["extension"]["extend"]
    assert ext["P1"]["estimate"]["n"] == 10 and ext["P1"]["reps"] == list(range(3, 13))
    assert ext["selection"] == frozen
    fb = ext["F-B"]["table"]["full_spot"]
    assert fb["3"]["V0"]["B"]["n"] == 6 and fb["10"]["V0"]["B"]["n"] == 10
    # A selection that no longer matches the frozen one raises.
    for u in e.units:
        if u["cand"] == "A" and u["variant"] == "V0" and u["rep"] in SEL and u["h"] == 10.0:
            u["C"] = 1000.0
    with pytest.raises(R.SelectionMismatch):
        R.analyze(e.grid(tmp_path / "bad", ext_dir=True), frozen=frozen)


def test_extension_undefined_ci_with_feasible_arms():
    p = {"status": "evaluated", "halfwidth": math.nan}
    assert R.extension_rule(p, {"status": "incomplete"})["extend"]
    assert not R.extension_rule({"status": "evaluated", "halfwidth": 0.01}, {"status": "not_evaluated"})["extend"]


# ------------------------------------------------------------------------------ event stream
def test_event_stream_digest_mismatch_raises(tmp_path):
    e = T.standard()
    for u in e.units:
        if u["mode"] == "failure_free":
            u["digest"] = f"ff-{u['cand']}"  # failure-free runs are excluded from the comparison
    g = e.grid(tmp_path / "ok")
    assert R.event_stream_check(g)["groups"] == 9
    for u in e.units:
        if u["cand"] == "C" and u["variant"] == "V1" and u["rep"] == 5:
            u["digest"] = "different"
    with pytest.raises(R.EventStreamMismatch):
        R.analyze(e.grid(tmp_path / "bad"))


def test_event_stream_groups_by_cell_and_reports_unchecked(tmp_path):
    e = T.standard(hs=(3.0, 10.0))
    for u in e.units:
        if u["h"] == 3.0:
            u["digest"] = f"h3-r{u['rep']}"
    g = e.grid(tmp_path)
    assert R.event_stream_check(g)["unchecked"] == []
    g.loc[g["key"] == "long_horizon:A:V0:10:4", "event_stream_sha256"] = None
    # review M3: a missing digest fails closed unless explicitly allowed.
    with pytest.raises(R.EventStreamMismatch, match="without an event-stream digest"):
        R.event_stream_check(g)
    out = R.event_stream_check(g, allow_unchecked=True)
    assert out["unchecked"] == ["long_horizon:A:V0:10:4"] and out["groups"] == 18
    with pytest.raises(R.EventStreamMismatch):
        R.analyze(g)
    assert R.analyze(g, R.Config(allow_unchecked_digests=True))["event_stream"]["unchecked"]


def test_event_stream_different_cutoff_in_one_group_raises(tmp_path):
    g = T.standard().grid(tmp_path)
    g.loc[g["key"] == "long_horizon:B:V1:10:5", "event_stream_cutoff_s"] = 40000.0
    with pytest.raises(R.EventStreamMismatch, match="differs"):
        R.event_stream_check(g)


# ------------------------------------------------------------------------------ early / late
def _subs(c0, c1, n0=495, n1=495, m=500):
    return [{"k": 0, "t0_s": 3600.0, "t1_s": 25200.0, "cost": c0, "n_counted": m, "n_slo": {"interactive": n0}},
            {"k": 1, "t0_s": 25200.0, "t1_s": 46800.0, "cost": c1, "n_counted": m, "n_slo": {"interactive": n1}}]


def test_horizon_sensitive_flag_and_per_half_classes(tmp_path):
    e = T.standard()
    for u in e.units:
        if u["cand"] == "A" and u["mode"] == "long_horizon" and u["rep"] in HO:
            late = 70.0 if u["variant"] == "V1" else 50.0
            u["sub"] = _subs(50.0 * (1 + 0.01 * (u["rep"] % 3)), late)
    hz = R.analyze(e.grid(tmp_path / "a"))["horizon"]
    assert hz["computed"] and hz["horizon_sensitive"] and hz["flag"] == "horizon-sensitive"
    assert hz["delta"]["value"] == pytest.approx(hz["L1_late"]["value"] - hz["L1_early"]["value"])
    assert hz["delta"]["value"] > M and hz["per_half"]["V1"]["late"]["class"] == "feasible"
    for u in e.units:
        if u["cand"] == "A" and u["variant"] == "V1" and u["rep"] in HO:
            u["sub"] = _subs(50.0, 60.0, n1=400)
    hz = R.analyze(e.grid(tmp_path / "b"))["horizon"]
    assert not hz["computed"] and hz["per_half"]["V1"]["late"]["class"] == "heldout_infeasible"
    for u in e.units:
        if u["cand"] == "A" and u["variant"] == "V1" and u["rep"] == 3:
            u["sub"] = _subs(50.0, 60.0)[:1]
    hz = R.analyze(e.grid(tmp_path / "c"))["horizon"]
    assert not hz["computed"] and "exactly 2 items" in hz["reason"]


# ------------------------------------------------------------------------------ marks, residuals, CLI
def test_spot_degraded_marks_and_residuals(tmp_path):
    e = T.standard()
    for u in e.units:
        if u["cand"] == "B" and u["variant"] == "V1":
            u["share"] = 0.1  # configured 0.2
    res = R.analyze(e.grid(tmp_path))
    deg = [d for d in res["spot_degraded"] if d["degraded"]]
    assert [(d["candidate"], d["variant"]) for d in deg] == [("B", "V1")]
    assert res["residuals"]["n_runs"] == 54 and res["residuals"]["max_abs"] == 0.0
    assert "B V1 h = 10 aggregated: realized 0.100 < 0.9 × 0.200" in REP.render(res)


def test_cli_writes_json_and_markdown(tmp_path, monkeypatch):
    from analysis import __main__ as CLI

    g = T.standard().grid(tmp_path / "x")
    monkeypatch.setattr(AG, "build_grid", lambda *a, **k: g)
    out = tmp_path / "out"
    assert CLI.main(["availability", str(tmp_path / "x" / "runs"), "--plan", str(tmp_path / "x" / "plan"),
                     "--out", str(out)]) == 0
    res = json.loads((out / "availability.json").read_text())
    assert res["trigger"]["v4"] and "finite-horizon pilot" in (out / "availability.md").read_text()
    assert CLI.main(["availability", str(tmp_path / "x" / "runs"), "--plan", str(tmp_path / "x" / "plan"),
                     "--out", str(tmp_path / "o2"), "--frozen", str(out / "availability.json")]) == 0


# ============================================================================== review regressions
def _drop(e, pred):
    e.units = [u for u in e.units if not pred(u)]
    return e


def test_review_m1_universe_candidate_absent_from_scope_is_incomplete(tmp_path):
    # C planned under V0 only: c_F,V1 must be incomplete (not silently ranging over A, B).
    e = _drop(T.standard(), lambda u: u["cand"] == "C" and u["variant"] == "V1")
    res = R.analyze(e.grid(tmp_path / "a"))
    s1 = res["selectors"]["c_F/V1@h=10"]
    assert s1["status"] == "incomplete" and "C" in s1["missing"]
    assert res["P1"]["status"] == "incomplete" and res["P2"]["status"] == "incomplete"
    # Candidate planned under V1 only: also part of the universe (base ∪ alt), so c_F,V0 is incomplete.
    e = _drop(T.standard(), lambda u: u["cand"] == "C" and u["variant"] == "V0")
    res = R.analyze(e.grid(tmp_path / "b"))
    assert res["selectors"]["c_F/V0@h=10"]["status"] == "incomplete"
    # Failure-free plan of a gate candidate absent: c_A incomplete.
    e = _drop(T.standard(), lambda u: u["cand"] == "B" and u["mode"] == "failure_free")
    assert R.analyze(e.grid(tmp_path / "c"))["selectors"]["c_A@h=10"]["status"] == "incomplete"
    # A pre-declared F-B cell with no plan is unresolved and incomplete, not skipped.
    fb = R.analyze(T.standard().grid(tmp_path / "d"))["F-B"]
    cell = fb["table"]["full_spot"]["3"]["V0"]
    assert cell["class"] == "unresolved" and cell["incomplete"]
    assert fb["status"] in ("incomplete", "fired")
    # Empty universe: incomplete.
    assert R.select("x", T.standard().grid(tmp_path / "e").iloc[0:0], [], []).status == "incomplete"


def test_review_m2_rep_subset_and_mismatch_fail_closed(tmp_path):
    g = T.standard().grid(tmp_path)
    x = R._Ctx(g, R.Config())
    # A requested rep that is not planned: missing (not a silently smaller pool).
    a = x.arm("OD", "ff", 10.0, reps=(3, 4, 99))
    assert a.cls == "missing" and "99" in a.reason
    # Different rep sets: contrast raises, rules go incomplete.
    a0, a1 = x.arm("A", "V0", 10.0), x.arm("A", "V1", 10.0)
    short = R.Arm("A", "V1", 10.0, "feasible", reps=a1.reps[:-1], data=a1.data)
    with pytest.raises(R.RepMismatch):
        R.contrast([(+1, short), (-1, a0)], 0.9)
    e2 = _drop(T.standard(), lambda u: u["cand"] == "A" and u["variant"] == "V1" and u["rep"] == 8)
    res = R.analyze(e2.grid(tmp_path / "b"))
    assert res["P1"]["status"] == "incomplete" and "reps differ" in res["P1"]["reason"]
    assert not res["P1"]["fired"] and res["P2"]["status"] == "incomplete"


def test_review_m4_unsupported_removal_and_partial_unsupported_arm(tmp_path):
    # A long-horizon unit of A unsupported at h = 10: A is removed from c_A too.
    e = T.standard()
    for u in e.units:
        if u["cand"] == "A" and u["variant"] == "V1" and u["rep"] == 5:
            u["state"] = "unsupported"
    res = R.analyze(e.grid(tmp_path))
    sA = res["selectors"]["c_A@h=10"]
    assert "A" in sA["removed"] and sA["chosen"] != "A"
    assert "A" in res["selectors"]["c_F/V0@h=10"]["removed"]
    # A partially unsupported arm is unsupported as a whole (other reps are never pooled alone).
    x = R._Ctx(e.grid(tmp_path / "b"), R.Config())
    arm = x.arm("A", "V1", 10.0)
    assert arm.cls == "unsupported" and "long_horizon:A:V1:10:5" in arm.reason and not arm.data


def test_review_m6_spot_degraded_per_h_and_secondary_variants(tmp_path):
    e = T.standard(hs=(3.0, 10.0))
    e.arm("B", "V1-od", 10.0, sf=0.2, share=0.05)
    for u in e.units:
        if u["cand"] == "B" and u["variant"] == "V1" and u["h"] == 3.0:
            u["share"] = 0.1
    res = R.analyze(e.grid(tmp_path))
    deg = sorted((d["candidate"], d["variant"], d["h"]) for d in res["spot_degraded"] if d["degraded"])
    assert deg == [("B", "V1", 3.0), ("B", "V1-od", 10.0)]
    md = REP.render(res)
    assert "B V1 h = 3 aggregated" in md and "B V1-od h = 10 aggregated" in md


def _dc_exp(a_v1_ho: dict, b_v1_ho: dict) -> "T.Exp":
    e = T.Exp()
    e.ff("A")
    e.ff("B")
    e.arm("A", "V0", 10.0, cost=100.0)
    e.arm("B", "V0", 10.0, cost=120.0, sf=0.2)
    e.arm("A", "V1", 10.0, cost=160.0, reps=SEL)
    e.arm("A", "V1", 10.0, reps=HO, **a_v1_ho)
    e.arm("B", "V1", 10.0, cost=130.0, sf=0.2, reps=SEL)
    e.arm("B", "V1", 10.0, sf=0.2, reps=HO, **b_v1_ho)
    return e


def test_review_minor1_decision_change_one_sided_and_target_feasible(tmp_path):
    # Negative S at a tier (c_F,V0 cheaper under V1 on held-out): reversal, not claimed.
    dc = R.analyze(_dc_exp({"cost": 100.0}, {"cost": 160.0}).grid(tmp_path / "a"))["decision_change"]
    assert dc["c_F,V1"] == "B" and dc["switching_cost"]["value"] < 0
    assert not dc["claimed"] and dc["reversal"]
    # heldout_infeasible (c_F,V0, V1) needs (c_F,V1, V1) feasible.
    dc = R.analyze(_dc_exp({"kind": "infeasible"}, {"kind": "unresolved"}).grid(tmp_path / "b"))["decision_change"]
    assert dc["arms"] == {"A": "heldout_infeasible", "B": "feasibility_unresolved"} and not dc["claimed"]
    dc = R.analyze(_dc_exp({"kind": "infeasible"}, {"cost": 130.0}).grid(tmp_path / "c"))["decision_change"]
    assert dc["claimed"]


def test_review_minor2_nan_in_ok_unit_raises_and_ledger_status_checked(tmp_path):
    g = T.standard().grid(tmp_path)
    bad = g.copy()
    bad.loc[bad["key"] == "failure_free:A:ff:0:1", "N"] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        R.analyze(bad)
    bad = g.copy()
    bad.loc[bad["key"] == "long_horizon:A:V0:10:4", "C"] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        R.analyze(bad)
    e = T.Exp()
    e.arm("A", "V0", 10.0, reps=(0,))
    dirs, runs, led = e.write(tmp_path / "s")
    units = AG.build_units(AG.load_plan_lines(dirs), AG.read_latest_index(runs), describe=T.describe,
                           fleet_class=T.fleet_class_by_sf)
    with pytest.raises(ValueError, match="ledger row status"):
        AG.attach_values(units, led.assign(status="error"))


def test_review_minor4_ledger_meta_merged_over_plan_dirs(tmp_path):
    from analysis import ledger as L

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "plan.jsonl").write_text(json.dumps({"planner_key": "k1", "meta": {"rep": 0}}) + "\n")
    (b / "plan.jsonl").write_text(json.dumps({"planner_key": "k1", "meta": {"rep": 0, "x": 1}}) + "\n"
                                  + json.dumps({"planner_key": "k9", "meta": {"rep": 9}}) + "\n")
    assert L.plan_meta([a, b]) == {"k1": {"rep": 0}, "k9": {"rep": 9}}
    assert L.plan_meta([tmp_path / "none"]) is None


def test_review_minor5_contrast_nan_for_nan_or_negative_sums():
    e = contrast_log_ratio_ci([(+1, [1.0, -5.0], [1.0, 1.0]), (-1, [1.0, 1.0], [1.0, 1.0])])
    assert math.isnan(e.value) and math.isnan(e.lo)
    e = contrast_log_ratio_ci([(+1, [1.0, math.nan], [1.0, 1.0]), (-1, [1.0, 1.0], [1.0, 1.0])])
    assert math.isnan(e.value)
    e = contrast_log_ratio_ci([(+1, [0.0, 0.0], [1.0, 1.0]), (-1, [1.0, 1.0], [1.0, 1.0])])
    assert e.value == -math.inf and math.isnan(e.lo)


def test_review_minor7_fb_n_per_cell_and_frozen_set_drift(tmp_path):
    e = T.standard(hs=(3.0, 10.0, 30.0))
    for c, sf, k in (("A", 1.0, 1.0), ("B", 0.2, 1.2), ("C", 0.5, 1.4)):
        e.arm(c, "V0", 10.0, cost=100.0 * k, sf=sf, reps=(9, 10, 11, 12), ext=True)
        e.arm(c, "V1", 10.0, cost=110.0 * k, sf=sf, reps=(9, 10, 11, 12), ext=True)
    for c, sf, k in (("A", 1.0, 0.8), ("B", 0.2, 0.9), ("C", 0.5, 1.0)):
        e.ff(c, cost=100.0 * k, sf=sf, reps=(9, 10, 11, 12), ext=True)
    e.ff("OD", reps=(9, 10, 11, 12), cost=150.0, sf=0.0, ext=True)
    res = R.analyze(e.grid(tmp_path / "a", ext_dir=True))
    fb = res["F-B"]
    assert fb["n_by_h"] == {"3": [6], "10": [10], "30": [6]} and fb["n_differs_across_h"]
    md = REP.render(res)
    assert "different n" in md and "n = 6" in md and "n = 10" in md
    # Frozen selection drift in both directions raises.
    base = R.analyze(T.standard(hs=(3.0, 10.0, 30.0)).grid(tmp_path / "b"))
    frozen = dict(base["selection"])
    with pytest.raises(R.SelectionMismatch, match="absent from this analysis"):
        R.analyze(T.standard(hs=(3.0, 10.0, 30.0)).grid(tmp_path / "c"),
                  frozen=dict(frozen, **{"c_F/V9@h=10": ["chosen", "A"]}))
    with pytest.raises(R.SelectionMismatch, match="not frozen"):
        R.analyze(T.standard(hs=(3.0, 10.0, 30.0)).grid(tmp_path / "d"),
                  frozen={k: v for k, v in frozen.items() if not k.startswith("c_OD")})


# ============================================================================== confirmation-review regressions
def test_review2_major1_fleet_class_scoped_to_analysed_slo(tmp_path):
    df = pd.DataFrame([
        # N = 4: spot 2 is spot_fraction_0.5; N − N_min(relaxed) = 2 must not make it ambiguous.
        {"candidate_key": "p-half", "fleet_n": 4, "aggregated_spot_count": 2, "n_min_interactive": 3, "n_min_relaxed": 2},
        {"candidate_key": "p-odb", "fleet_n": 4, "aggregated_spot_count": 1, "n_min_interactive": 3, "n_min_relaxed": 2},
        # A relaxed-only on_demand_base fleet (17 − 10 = 7 spot) is not interactive's on_demand_base.
        {"candidate_key": "g-relaxed-odb", "fleet_n": 17, "aggregated_spot_count": 7, "n_min_interactive": 16,
         "n_min_relaxed": 10},
    ])
    fc = AG.fleet_classes_from_candidates(df.iloc[:2])
    assert fc == {"p-half": "spot_fraction_0.5", "p-odb": "on_demand_base"}
    with pytest.raises(AG.FleetClassError, match="no class"):
        AG.fleet_classes_from_candidates(df.iloc[2:])
    assert AG.fleet_classes_from_candidates(df.iloc[2:], slo="relaxed") == {"g-relaxed-odb": "on_demand_base"}
    with pytest.raises(AG.FleetClassError, match="n_min_batch"):
        AG.fleet_classes_from_candidates(df, slo="batch")
    # Threaded through build_units (default path, candidates.parquet).
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "k.toml").write_text('[environment]\navailability = "always"\nh_per_instance_day = 10.0\n'
                                              '[candidate.aggregated]\nreplicas = 4\nspot_fraction = 0.5\n')
    line = {"planner_key": "k", "status": "planned", "toml": "runs/k.toml", "_plan_dir": str(tmp_path),
            "meta": {"mode": "long_horizon", "rep": 3, "split": "heldout", "candidate_key": "p-half", "cell": "c",
                     "ff_cell": "f"}}
    df.iloc[:1].to_parquet(tmp_path / "candidates.parquet")
    assert AG.build_units({"k": line}, {"k": {"status": "ok"}}).loc[0, "fleet_class"] == "spot_fraction_0.5"
    with pytest.raises(AG.FleetClassError):  # relaxed: 4 − 2 = 2 = round(0.5·4) → ambiguous
        AG.build_units({"k": line}, {"k": {"status": "ok"}}, slo="relaxed")


def test_review2_major2_secondary_unsupported_never_removes_from_primary(tmp_path):
    e = T.standard()
    e.arm("A", "V1-od", 10.0)
    e.arm("A", "V2", 10.0, cost=120.0)
    e.arm("B", "V2", 10.0, cost=144.0, sf=0.2)
    e.arm("C", "V2", 10.0, cost=168.0, sf=0.5)
    for u in e.units:
        if u["cand"] == "A" and u["variant"] in ("V1-od", "V2") and u["rep"] == 4:
            u["state"] = "unsupported"
    res = R.analyze(e.grid(tmp_path))
    for name in ("c_A@h=10", "c_F/V0@h=10", "c_F/V1@h=10", "c_sigma/full_spot/V0@h=10"):
        assert "A" not in res["selectors"][name]["removed"], name
    assert res["selectors"]["c_F/V0@h=10"]["chosen"] == "A" and res["P1"]["status"] == "evaluated"
    # The secondary selector removes its own variant's unsupported candidate only.
    assert res["selectors"]["c_F/V2@h=10"]["removed"] == ["A"]


def test_review2_minor1_fb_n_on_infeasible_cells_and_single_n_in_markdown(tmp_path):
    e = T.Exp()
    e.ff("A")
    e.ff("OD", cost=150.0, sf=0.0)
    e.arm("A", "V0", 10.0)
    e.arm("A", "V1", 10.0, kind="infeasible", reps=HO)
    e.arm("A", "V1", 10.0, reps=SEL)
    res = R.analyze(e.grid(tmp_path), R.Config(fb_hs=(10.0,)))
    fs = res["F-B"]["table"]["full_spot"]["10"]
    assert fs["V1"]["class"] == "infeasible" and fs["V1"]["n"] == 6 and fs["V0"]["n"] == 6
    assert res["F-B"]["n_by_h"] == {"10": [6]}
    row = next(l for l in REP.render(res).splitlines() if l.startswith("| full_spot | 10 |"))
    assert row.count("n = 6") == 2  # once per cell (B cell: inside the estimate only)


def test_review2_minor3_defensive_guards(tmp_path):
    e = T.Exp()
    e.arm("A", "V0", 10.0, reps=(0,))
    dirs, runs, led = e.write(tmp_path / "s")
    units = AG.build_units(AG.load_plan_lines(dirs), AG.read_latest_index(runs), describe=T.describe,
                           fleet_class=T.fleet_class_by_sf)
    led = led.astype({"cost": object})
    led.loc[0, "cost"] = None
    assert math.isnan(AG.attach_values(units, led).loc[0, "C"])  # None → NaN (rejected by the rules), no TypeError
    g = T.standard().grid(tmp_path / "g")
    g.loc[g["key"] == "long_horizon:A:V0:10:4", "event_stream_n_events"] = None
    with pytest.raises(R.EventStreamMismatch, match="without an event-stream digest"):
        R.event_stream_check(g)
    # Non-finite sub-window values of a P1 arm raise in the early/late split.
    e = T.standard()
    for u in e.units:
        if u["cand"] == "A" and u["variant"] == "V1" and u["rep"] == 3 and u["mode"] == "long_horizon":
            u["sub"] = [{"k": 0, "t0_s": 3600.0, "t1_s": 25200.0, "cost": float("nan"), "n_counted": 500,
                         "n_slo": {"interactive": 495}},
                        {"k": 1, "t0_s": 25200.0, "t1_s": 46800.0, "cost": 50.0, "n_counted": 500,
                         "n_slo": {"interactive": 495}}]
    with pytest.raises(ValueError, match="sub-window"):
        R.analyze(e.grid(tmp_path / "h"))
