"""Rule checks of the recovery-reference compare (tools/recovery_reference/compare.py) on
hand-built simulator records: good records pass; each injected bad record must fail."""

import copy

from tools.recovery_reference.compare import Diff, attempt_invariants, detection_totals, victim_fates
from tools.recovery_reference.model import Instance

# Initial spot instance 0: zero-lead kill at 100, detected at 105 (detect_s = 5).
# Replacement 3: launched at 105, serving from 118, killed at 700.
# Replacement 4: launched at 105, killed at 112 during its startup (ready would be 118).


def insts():
    v0 = Instance(0, "spot", False, 0.0, 0.0, 0.0, noticed_s=100.0, deadline_s=100.0, ended_s=100.0,
                  end_kind="provider_kill", detected_s=105.0)
    r3 = Instance(3, "spot", False, 105.0, 105.0, 118.0, purpose="replacement", noticed_s=700.0,
                  deadline_s=700.0, ended_s=700.0, end_kind="provider_kill")
    r4 = Instance(4, "spot", False, 105.0, 105.0, 118.0, purpose="replacement", noticed_s=112.0,
                  deadline_s=112.0, ended_s=112.0, end_kind="provider_kill")
    return [v0, r3, r4]


def mark(kind, t, inst=None):
    return {"kind": kind, "t_s": t, "instance": inst}


def req(n, marks, status="completed", final_s=800.0):
    return {"copy": 0, "req_id": f"{n:06d}", "recovery": marks, "status": status, "final_s": final_s}


def good():
    return [
        # in flight at the kill: fails at 100, held, resubmitted at detection
        req(1, [mark("noticed", 100.0, 0), mark("failed", 100.0, 0), mark("resubmit", 105.0)]),
        # routed to the dead replica in the window: fails at detection
        req(2, [mark("failed", 105.0, 0), mark("resubmit", 105.0)]),
        # first attempt on the victim, second on replacement 3 (backlog at its kill at 700)
        req(3, [mark("noticed", 100.0, 0), mark("failed", 100.0, 0), mark("resubmit", 105.0),
                mark("noticed", 700.0, 3), mark("failed", 700.0, 3), mark("resubmit", 700.0)]),
        # failed at the kill, timed out while held: a final status, no resubmit
        req(4, [mark("failed", 100.0, 0)], status="timed_out", final_s=103.0),
    ]


def bad_rows(reqs):
    d = Diff()
    attempt_invariants(d, reqs, insts())
    return [r[1] for r in d.mismatches]


def test_good_records_pass():
    assert bad_rows(good()) == []


def test_replacement_failure_at_an_impossible_time_fails():
    """Injected case 1: a failure on a replacement at 650, neither its kill (700) nor any other
    loss time of it. One failed mark on a replacement no longer exempts the request."""
    reqs = good()
    reqs[2]["recovery"][4] = mark("failed", 650.0, 3)
    assert bad_rows(reqs) == ["failures not at a kill / detection / notice of their instance"]


def test_replacement_failure_before_it_serves_fails():
    reqs = good() + [req(5, [mark("failed", 112.0, 4), mark("resubmit", 112.0)])]
    assert bad_rows(reqs) == ["failures before their instance serves"]


def test_initial_attempt_still_checked_when_a_replacement_attempt_exists():
    """The initial-victim attempt of a request that also failed on a replacement is checked: a
    failure at 103 (neither the kill at 100 nor the detection at 105) is caught, and its fate on
    the victim is still read from its marks there."""
    reqs = good()
    assert victim_fates(reqs, insts())["0/000003"] == "recomputed_at_kill"
    reqs[2]["recovery"][1] = mark("failed", 103.0, 0)
    assert bad_rows(reqs) == ["failures not at a kill / detection / notice of their instance"]


def test_duplicate_failed_mark_fails():
    """Injected case 2: two failures in one attempt (no resubmit between)."""
    reqs = good()
    reqs[0]["recovery"].insert(2, mark("failed", 100.0, 0))
    assert bad_rows(reqs) == ["attempts failing twice (no resubmit between)"]


def test_failure_without_resubmit_fails():
    """Injected case 3: a failure followed by neither a resubmit nor a final status."""
    reqs = good()
    reqs[1]["recovery"] = [mark("failed", 105.0, 0)]
    assert bad_rows(reqs) == ["failures without a resubmit or a final status"]
    reqs[1]["status"] = "censored"
    assert bad_rows(reqs) == ["failures without a resubmit or a final status"]


def detect_rows(failed_at_kill=3, failed_at_detect=1, routed=1):
    evs = [{"kind": "detect", "instance": 0, "t_s": 105.0,
            "details": {"kill_s": 100.0, "failed_at_kill": failed_at_kill,
                        "failed_at_detect": failed_at_detect, "routed_to_dead": routed}}]
    summ = {"detection": {"detect_s": 5.0, "deferred_kills": 1, "routed_to_dead": routed,
                          "failed_at_detect": failed_at_detect}}
    return evs, summ


def total_rows(reqs, evs, summ):
    d = Diff()
    detection_totals(d, reqs, evs, summ)
    return [r[1] for r in d.mismatches]


def test_detection_totals_exact_under_any_router():
    reqs = [r for r in good() if r["status"] == "completed"]
    assert total_rows(reqs, *detect_rows(failed_at_kill=2)) == []
    # routed_to_dead must equal failed_at_detect when nothing ended while parked
    evs, summ = detect_rows(failed_at_kill=2, routed=2)
    assert total_rows(reqs, evs, summ) == ["routed_to_dead - failed_at_detect (requests ending while parked)"]
    # a counter that disagrees with the failed marks
    assert total_rows(reqs, *detect_rows(failed_at_kill=3)) == ["detect.failed_at_kill == failed marks at the kill"]
    # one request timed out inside the window: routed may exceed failed_at_detect by one
    parked = req(9, [], status="timed_out", final_s=102.0)
    evs, summ = detect_rows(failed_at_kill=2, routed=2)
    assert total_rows(reqs + [parked], evs, summ) == []
    evs, summ = detect_rows(failed_at_kill=2, routed=3)
    assert total_rows(reqs + [parked], evs, summ) != []


def test_good_records_are_not_mutated():
    reqs = good()
    before = copy.deepcopy(reqs)
    bad_rows(reqs)
    assert reqs == before
