import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import ff_rebill
from tools.planner.legacy_pricing import legacy_equivalent, legacy_ineligibility, rebill_eligible

PROVIDER = Path(__file__).resolve().parents[2] / "providers/aws.toml"


@pytest.mark.parametrize(("table", "key", "value"), [
    ("cell", "pricing", {"model": "trace"}),
    ("cell", "pricing", {"model": "pool_constant"}),
    ("cell", "pricing", {"model": "discount", "stat": "median"}),
    ("environment", "price_cap", {}),
    ("environment", "availability", "custom"),
    ("environment", "availability_window_start", "kill"),
    ("environment", "unavailable", {"samples_s": [10]}),
    ("environment", "launch", {"spot": {"p_available": 0.5}}),
    ("cell", "reservations", []),
    ("cell", "commitments", []),
    ("cell", "extras", {}),
    ("lifecycle", "max_runtime_s", 86400),
    ("cell", "unknown", True),
    ("provider", "schema", "provider.v3"),
    ("billing", "rules", "azure_linux_v1"),
    ("billing", "rounding", "down"),
    ("billing", "granularity_s", 60),
    ("sku", "billing", {"rules": "aws_linux_v1"}),
    ("sku", "spot_per_hour", 8),
    ("capacity", "on_demand_guaranteed", True),
    ("role", "market_mix", [{"slot": "active", "market": "capacity_block", "count": 1}]),
    ("role", "standby_market", "odcr"),
])
def test_legacy_allow_list_refuses_each_nonlegacy_key(table, key, value):
    provider = tomllib.loads(PROVIDER.read_text())
    cell = {"environment": {"pricing": {"model": "discount"}}, "lifecycle": {},
            "candidate": {"aggregated": {"instance_type": "p5.48xlarge", "replicas": 1, "tp": 8}}}
    tables = dict(cell, cell=cell, provider=provider, billing=provider["billing"],
                  sku=provider["instance_type"][0], capacity=provider["capacity"],
                  role=cell["candidate"]["aggregated"])
    tables[table][key] = value
    assert not legacy_equivalent(cell, provider)
    assert not rebill_eligible(cell, provider)
    assert legacy_ineligibility(cell, provider)


@pytest.mark.parametrize("explicit", [False, True])
def test_legacy_allow_list_admits_legacy_markets_and_defaults(explicit):
    provider = tomllib.loads(PROVIDER.read_text())
    role = {"instance_type": "p5.48xlarge", "tp": 8, "replicas": 2}
    cell = {"candidate": {"aggregated": role}}
    if explicit:
        cell.update(environment={"availability": "windowed", "availability_window_start": "event"},
                    pricing={"model": "discount"})
        role["market_mix"] = [{"slot": "active", "market": m, "count": 1} for m in ("spot", "on_demand")]
    assert legacy_equivalent(cell, provider)
    assert rebill_eligible(cell, provider)


@pytest.mark.parametrize("pricing", ["trace", "pool_constant"])
def test_analysis_refuses_ineligible_saved_runs(pricing):
    cfg = {"provider": str(PROVIDER), "pricing": {"model": pricing}}
    with pytest.raises(ValueError, match="rebill_ineligible.*pricing"):
        ff_rebill.rebill_factors(cfg, {})
    with pytest.raises(ValueError, match="rebill_ineligible.*pricing"):
        ff_rebill.rebill_row(pd.Series(dtype=object), cfg, "sib", {})


def test_analysis_refuses_ineligible_cell_metadata():
    row = {"meta_ff_rebill_eligible": False, "meta_ff_siblings": [{"candidate_key": "sib", "table": {}}]}
    with pytest.raises(ValueError, match="rebill_ineligible.*marked"):
        ff_rebill.expand(pd.DataFrame([row]))


def test_analysis_refuses_numpy_false_metadata():
    with pytest.raises(ValueError, match="rebill_ineligible.*marked"):
        ff_rebill.check_rebill_metadata({"ff_rebill_eligible": np.bool_(False)})


def test_weight_source_allow_list():
    provider = tomllib.loads(PROVIDER.read_text())
    weight_source = {"per_client_gbps": 10, "aggregate_gbps": 20}
    cell = {"network": {"weight_source": weight_source}}
    assert legacy_equivalent(cell, provider)
    weight_source["path"] = "internet_nat"
    assert legacy_ineligibility(cell, provider).startswith("network.weight_source.path")


def test_weight_source_list_axis_is_inspected():
    from tools.planner.legacy_pricing import legacy_ineligibility
    provider = {}
    swept = {"network": {"weight_source": [{"per_client_gbps": 10, "path": "internet_nat"}]}}
    assert "network.weight_source.path" in (legacy_ineligibility(swept, provider) or "")
    values = {"network": {"weight_source": {"values": [{"per_client_gbps": 10}]}}}
    assert legacy_ineligibility(values, provider) is None or "weight_source" not in legacy_ineligibility(values, provider)
