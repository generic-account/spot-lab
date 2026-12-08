"""The policy-comparison specs (experiments/policies_llama70b_pd) must differ only in routing and recovery.

Every arm has to see the same arrivals, fleets, windows, SLOs, hazards and seeds; otherwise the
comparison would mix policy effects with design differences.
"""
import copy
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPECS = ROOT / "experiments" / "policies_llama70b_pd"

# Keys an arm may set differently: name, routers, recovery policy, OPF fallback, standby per role.
ARM_KEYS = (("name",), ("engine",), ("search", "policy"), ("search", "od_fallback"),
            ("search", "prefill", "standby"), ("search", "decode", "standby"))


def _load(stem: str) -> dict:
    return tomllib.loads((SPECS / f"{stem}.toml").read_text())


def _common(spec: dict) -> dict:
    spec = copy.deepcopy(spec)
    for path in ARM_KEYS:
        node = spec
        for key in path[:-1]:
            node = node.get(key, {})
        node.pop(path[-1], None)
    return spec


def test_arms_differ_only_in_routing_and_recovery():
    stems = sorted(p.stem for p in SPECS.glob("*.toml"))
    assert stems == ["kvaware_drain", "kvaware_opf", "leastloaded_drain", "spotweave_drain"]
    base = _common(_load(stems[0]))
    for stem in stems[1:]:
        assert _common(_load(stem)) == base, stem


def test_arm_settings():
    sw = _load("spotweave_drain")
    assert sw["engine"] == {"router": {"policy": "spotweave"}}
    assert sw["search"]["policy"] == ["drain"]
    ll = _load("leastloaded_drain")
    assert ll["engine"]["router"] == ll["engine"]["decode_router"] == {"policy": "least_loaded"}
    assert "engine" not in _load("kvaware_drain")
    opf = _load("kvaware_opf")
    assert "engine" not in opf
    assert opf["search"]["policy"] == ["overprovision_fallback"]
    assert opf["search"]["od_fallback"] == [True]
    assert opf["search"]["prefill"]["standby"] == opf["search"]["decode"]["standby"] == [1]
    for stem in ("spotweave_drain", "kvaware_drain", "leastloaded_drain"):
        spec = _load(stem)
        assert spec["search"]["prefill"]["standby"] == spec["search"]["decode"]["standby"] == [0]
