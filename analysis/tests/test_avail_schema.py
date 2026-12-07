"""availability.md §5 output rules (`tools.common.outputs_schema.validate_availability_blocks`) on
the outputs fixture `spotlab/tests/fixtures/avail_outputs_v1/` (written by the Rust driver, WP R3;
see its README) and on targeted mutations of it. Mutations are relative to the fixture's values."""
from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path

import pytest

from tools.common import outputs_schema as S

FIX = Path(__file__).resolve().parents[2] / "spotlab" / "tests" / "fixtures" / "avail_outputs_v1"
POOL = "t1.gpu|z1|spot"
SIM_END = json.loads((FIX / "sim_end.json").read_text())["sim_end_s"]


@pytest.fixture()
def fx():
    return (json.loads((FIX / "summary.json").read_text()), S.read_jsonl(FIX / "instance_events.jsonl"),
            S.read_jsonl(FIX / "instances.jsonl"))


def check(summary, evs, insts, sim_end=SIM_END):
    return S.validate_availability_blocks(summary, evs, insts, sim_end_s=sim_end)


def test_outputs_fixture_validates(fx):
    assert check(*fx) == []
    s, evs, _ = fx
    outcomes = {e["details"]["window"]["outcome"] for e in evs if e["kind"] == "pool_event"}
    assert outcomes == set(S.WINDOW_OUTCOMES)  # opened (with and without a draw), suppressed, not_triggered, n/a
    assert any(e["details"]["window"].get("u", 0) is None for e in evs if e["kind"] == "pool_event")
    assert set(S.SUMMARY_V1_OPTIONAL_KEYS) <= set(s) and set(S.SUMMARY_V1_OPTIONAL_KEYS) <= set(S.SUMMARY_V1_KEYS)


def test_fixture_event_stream_digest_is_the_spec_format(fx):
    """§5: one line per consumed event with t < t_end, in consumption order:
    pool, event_id, t bits (016x), severity JSON, unavailable_s JSON, shock_id JSON."""
    s, evs, _ = fx

    def j(x):
        return "null" if x is None else repr(x)

    lines = ""
    for e in evs:
        if e["kind"] == "pool_event" and e["t_s"] < s["window"][1]:
            d = e["details"]
            sev = '{"kind":"%s","value":%s}' % (d["severity"]["kind"], j(d["severity"]["value"]))
            lines += f"{d['pool']}\t{e['event_id']}\t{struct.pack('>d', e['t_s']).hex()}\t{sev}\t{j(d['unavailable_s'])}\tnull\n"
    assert lines == (FIX / "event_stream.txt").read_text()
    assert hashlib.sha256(lines.encode()).hexdigest() == s["event_stream"]["sha256"]
    assert s["event_stream"]["n_events"] == lines.count("\n")


def _pe(evs, eid):
    return next(e for e in evs if e["kind"] == "pool_event" and e["event_id"] == eid)


@pytest.mark.parametrize("window,ok", [
    ({"outcome": "opened", "start_s": 1.0, "end1_s": 2.0, "end_s": 3.0, "d_s": 1.0, "u": 0.5, "set": "pooled"}, True),
    ({"outcome": "opened", "start_s": 1.0, "end1_s": 2.0, "end_s": 3.0, "d_s": 1.0, "u": None, "set": None}, True),
    ({"outcome": "not_triggered"}, True),
    ({"outcome": "not_applicable"}, True),
    ({"outcome": "suppressed", "open_until_s": 9.0}, True),
    ({"outcome": "opened", "start_s": 1.0, "end1_s": 2.0, "end_s": 3.0, "d_s": 1.0, "u": 0.5}, False),  # set missing
    ({"outcome": "opened", "start_s": 1.0, "end1_s": 2.0, "end_s": 3.0, "d_s": 1.0, "u": 1.5, "set": "x"}, False),
    ({"outcome": "opened", "start_s": 5.0, "end1_s": 2.0, "end_s": 3.0, "d_s": 1.0, "u": None, "set": None}, False),
    ({"outcome": "suppressed"}, False),
    ({"outcome": "not_triggered", "u": 0.1}, False),
    ({"outcome": "triggered"}, False),
])
def test_window_outcome_serde_forms(window, ok):
    assert (S.check_window_details(window, "w") == []) == ok


def _mut(fx, f):
    s, evs, insts = copy.deepcopy(fx)
    f(s, evs, insts)
    return check(s, evs, insts)


def _bump(d, k, by):
    d[k] += by


@pytest.mark.parametrize("name,f,needle", [
    ("inv1", lambda s, e, i: _bump(s["availability"]["per_pool"][POOL], "opened_window", 1), "invariant 1"),
    ("inv2", lambda s, e, i: _bump(s["per_pool"][POOL], "pool_events", -1), "invariant 2"),
    ("inv3", lambda s, e, i: s["availability"]["per_pool"][POOL].update(refusals_run=3, refusals_window=3), "invariant 3"),
    ("inv4w", lambda s, e, i: s["availability"]["per_pool"][POOL].update(coverage_s_window=50000.0,
                                                                         coverage_s_run=50000.0), "invariant 4"),
    ("inv4r", lambda s, e, i: s["availability"]["per_pool"][POOL].update(coverage_s_run=SIM_END + 100.0), "invariant 4"),
    ("inv5", lambda s, e, i: s["event_stream"].update(n_events=3), "invariant 5"),
    ("rows", lambda s, e, i: _pe(e, 4)["details"].update(window={"outcome": "not_applicable"}), "outcome counts"),
    ("no_window", lambda s, e, i: _pe(e, 4)["details"].pop("window"), "without details.window"),
    ("window_wo_avail", lambda s, e, i: s.pop("availability"), "without summary.availability"),
    ("counter_keys", lambda s, e, i: s["availability"]["per_pool"][POOL].pop("refusals_run"), "keys must be"),
    ("bad_pool", lambda s, e, i: s["availability"]["per_pool"].update({"p5": s["availability"]["per_pool"][POOL]}),
     "canonical PoolKey"),
    ("lu_keys", lambda s, e, i: next(x for x in e if x["kind"] == "launch_unavailable")["details"].pop("key_ns"),
     "must carry all of"),
    ("lu_reason", lambda s, e, i: next(x for x in e if x["kind"] == "launch_unavailable")["details"].update(reason="cap"),
     "window_event_id must be null"),
    ("lu_retry", lambda s, e, i: next(x for x in e if x["kind"] == "launch_unavailable")["details"].update(retry_at_s=1.0),
     "retry_at_s"),
    ("purpose_missing", lambda s, e, i: i[0].pop("purpose"), "purpose None"),
    ("purpose_wo_mix", lambda s, e, i: s.pop("fleet_mix"), "purpose without summary.fleet_mix"),
    ("mix_keys", lambda s, e, i: s["fleet_mix"]["aggregated"].pop("deficit_s"), "keys must be"),
    ("mix_share", lambda s, e, i: s["fleet_mix"]["aggregated"].update(realized_spot_share=1.5), "realized_spot_share"),
    ("mix_counters", lambda s, e, i: s["fleet_mix"]["aggregated"]["rebalance"].pop("drained"), "rebalance: keys"),
    ("mix_sub", lambda s, e, i: s["fleet_mix"]["aggregated"]["subwindows"].pop(), "one entry per"),
    ("es_version", lambda s, e, i: s["event_stream"].update(version="v0"), "version"),
    ("es_cutoff", lambda s, e, i: s["event_stream"].update(cutoff_s=1.0), "cutoff_s"),
    ("es_sha", lambda s, e, i: s["event_stream"].update(sha256="xyz"), "sha256"),
    ("sw_residual", lambda s, e, i: _bump(s["subwindows"], "residual_cost", 1.0), "residual_cost"),
    ("sw_count", lambda s, e, i: s["subwindows"]["items"].pop(), "items != ⌈"),
    ("sw_bill", lambda s, e, i: s["subwindows"]["items"][0]["bill"].update(total=1.0), "bill: total"),
    ("sw_t1", lambda s, e, i: _bump(s["subwindows"]["items"][1], "t1_s", -50.0), "t0_s, t1_s"),
    ("sw_n", lambda s, e, i: _bump(s["subwindows"]["items"][1], "n_counted", 1), "Σ n_counted"),
    ("sw_slo", lambda s, e, i: [_bump(s["subwindows"]["items"][1]["n_slo"], k, -1)
                                for k in list(s["subwindows"]["items"][1]["n_slo"])[:1]], "Σ n_slo"),
    # review minor 6: a pool with window pool events or window refusals must be in availability.per_pool.
    ("pool_dropped", lambda s, e, i: s["availability"]["per_pool"].pop(POOL), "missing pool"),
    ("pool_events_other", lambda s, e, i: s["per_pool"].update({"t2.gpu|z1|spot": {
        **s["per_pool"][POOL], "pool_events": 2}}), "missing pool t2.gpu|z1|spot"),
    # R3 review minor: every summary.per_pool pool, events or not (an instantiated pool outside
    # an explicit pool_universe), and every instance's pool.
    ("pool_instantiated", lambda s, e, i: s["per_pool"].update({"t3.gpu|z1|spot": {
        **s["per_pool"][POOL], "pool_events": 0}}), "missing pool t3.gpu|z1|spot"),
    ("pool_instance", lambda s, e, i: i[0].update(pool="t4.gpu|z1|spot"), "missing pool t4.gpu|z1|spot"),
])
def test_mutations_are_rejected(fx, name, f, needle):
    errs = _mut(fx, f)
    assert any(needle in x for x in errs), (name, errs)


def _note(evs, which=None, **upd):
    n = next(e for e in evs if e["kind"] == "opf_note" and (which is None or e["details"].get("transition") == which))
    n["details"].update(upd)
    return n


def test_invariant_6_policy_notes(fx):
    s, evs, insts = copy.deepcopy(fx)
    i = next(k for k, e in enumerate(evs) if e["kind"] == "opf_note" and e["details"].get("transition") == "drained")
    extra = copy.deepcopy(evs[i])
    extra["details"]["transition"] = "drain_timeout"
    assert any("terminal transitions" in x for x in check(s, evs[:i + 1] + [extra] + evs[i + 1:], insts))
    # Confirmation review minor 2: notes that open or close ownership carry the replacement id.
    s, evs, insts = copy.deepcopy(fx)
    _note(evs, "committed", spot=None)
    assert any("committed must name replacement" in x for x in check(s, evs, insts))
    s, evs, insts = copy.deepcopy(fx)
    _note(evs, "prespin_started", spot=None)
    assert any("prespin_started must name its replacement" in x for x in check(s, evs, insts))
    s, evs, insts = copy.deepcopy(fx)
    _note(evs, "drained", transition="abandoned")
    assert any("committed followed by 'abandoned'" in x for x in check(s, evs, insts))
    s, evs, insts = copy.deepcopy(fx)
    j = next(k for k, e in enumerate(evs) if e["kind"] == "opf_note" and e["details"]["note"] == "recovery")
    dup = copy.deepcopy(evs[j])
    dup["details"] = {"note": "recovery", "victim": 0, "phase": "kill", "outcome": "adopted", "inst": 3}
    assert any("victim 0 has 2" in x for x in check(s, evs + [dup], insts))
    # Open at the run end is fine: drop the terminal `drained` (and the matching counter stays consistent).
    s, evs, insts = copy.deepcopy(fx)
    evs = [e for e in evs if not (e["kind"] == "opf_note" and e["details"].get("transition") == "drained")]
    assert check(s, evs, insts) == []
    # Typed note shapes.
    assert S.check_policy_note({"note": "recovery", "victim": 1, "phase": "retry", "outcome": "retry", "at": 9.0}, "n") == []
    assert S.check_policy_note({"note": "recovery", "victim": 1, "phase": "notice", "outcome": "open"}, "n") == []
    assert S.check_policy_note({"note": "recovery", "victim": 1, "phase": "notice", "outcome": "promoted"}, "n")
    assert S.check_policy_note({"note": "rebalance", "od": 1, "spot": None, "transition": "x", "reason": "none"}, "n")


def test_review_m5_instances_match_record_rs(fx):
    """record.rs: censored instances have ended_s null; initiator is provider | user | null;
    age_at_kill_s = ended_s − running_s for provider kills only; concurrent instances of one pool
    hold distinct slots; refusals of one (pool, key_ns, slot) count attempts 0, 1, 2, …"""
    _, evs, insts = fx
    by = {i["id"]: i for i in insts}
    assert all(i["ended_s"] is None for i in insts if i["end_kind"] == "censored")
    assert {i["initiator"] for i in insts} <= {"provider", "user", None} and by[2]["initiator"] == "user"
    assert by[0]["end_kind"] == "provider_kill"
    assert by[0]["age_at_kill_s"] == by[0]["ended_s"] - by[0]["running_s"] > 0
    assert all(i["age_at_kill_s"] is None for i in insts if i["end_kind"] != "provider_kill")
    for a in insts:  # concurrent instances of one pool hold distinct slots
        for b in insts:
            if a["id"] < b["id"] and a["pool"] == b["pool"] and \
                    b["launched_s"] < (a["ended_s"] if a["ended_s"] is not None else float("inf")):
                assert a["slot"] != b["slot"], (a["id"], b["id"])
    assert by[1]["pool"] == by[2]["pool"] and by[1]["slot"] != by[2]["slot"]
    att = {}
    for e in evs:
        if e["kind"] == "launch_unavailable":
            d = e["details"]
            att.setdefault((d["pool"], d["key_ns"], d["slot"]), []).append(d["attempt"])
    assert att and all(a == list(range(len(a))) for a in att.values()), att


def test_legacy_runs_without_availability_blocks_still_validate():
    from analysis.tests.test_outputs_schema import A, B

    assert S.validate_run_dir(A) == [] and S.validate_run_dir(B) == []


def test_subwindow_bounds_match_record_rs():
    """Review M3: the item count and bounds are exact in floating point (no zero-width last item)."""
    assert len(S.subwindow_bounds(0.0, 0.30000000000000004, 0.1)) == 4  # three items, not four
    assert S.subwindow_bounds(50.0, 50.5, 0.1)[3] == 50.0 + 3 * 0.1
    assert S.subwindow_bounds(0.0, 2.5, 1.0) == [0.0, 1.0, 2.0, 2.5]
    assert S.subwindow_bounds(0.0, 3.0, 1.0) == [0.0, 1.0, 2.0, 3.0]
    assert S.subwindow_bounds(5.0, 5.0, 1.0) == []
    # Confirmation review minor 1: no zero-width items when Δ is below the double spacing.
    assert S.subwindow_bounds(1000000.0, 1000000.0000000001, 1e-11) == [1000000.0, 1000000.0000000001]
