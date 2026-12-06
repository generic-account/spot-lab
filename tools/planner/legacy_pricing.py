"""Shared eligibility contract for legacy dominance and failure-free rebilling."""

from .catalog import read_provider as read_provider
from .layout import MarketCounts, RoleLayout

ROLES = ("aggregated", "prefill", "decode")
MARKETS = ("spot", "on_demand")
_TOP = frozenset("""
schema name experiment model provider defaults timing workload windows slo timeouts search
lifecycle network environment runs budget robustness frontier outputs speculation pricing
mode rep split seed_base survival_seed_base zone pool_universe engine candidate policy pair roles t0_utc
_v3 _defaults_doc
""".split())
_ENV = frozenset("""
process victim availability notice discount h_per_instance_day h_by_pool shape regime_chain rho
market_h_per_instance_day shock_severity_shared per_type_hazard_ratio availability_window_start pricing
""".split())
_LIFECYCLE = frozenset("pending_s boot_s init_s promotion_latency_s standby_weights_resident".split())
_NETWORK = frozenset("""
weight_source weight_source_per_client_gbps weight_source_aggregate_gbps deser_gbps
deser_gbps_per_gpu deser_scope parallel_streams burst_s transport_efficiency loader sharing
class_weights class_priority handoff_flow_cap handoff_protocol
""".split())
_POLICY = frozenset("""
policy replace_at max_concurrent_migrations_per_source migration_mode migration_setup_s safety_s
p_finish replan_s lambda rebalance rebalance_probe_s rebalance_cooldown_s rebalance_budget_frac
rebalance_drain_timeout_s od_fallback pp_detect_s pp_restart_s pp_reload pp_local_reload_gbps
pp_shrink_grace_s pp_restore spotserve_init_s detect_s
""".split())
_SEARCH = _POLICY | frozenset((*ROLES, *"""
multi_instance variant concurrency pd_pairs pd_ratio spot_fraction_coupling ff_rebill policy_scope
shape_screen _drop_opf_without_standby
""".split()))
_SEARCH_ROLE = _POLICY | frozenset("""
instance_types tp ep pp dp_attention replicas spot_fraction standby standby_market spec
fleet max_instances on_demand_base
""".split())
_PROVIDER = frozenset("schema name as_of billing notice transfer capacity network regions instance_type".split())
_TYPE = frozenset("""
name gpu gpus hbm_gib_per_gpu intra_node nic_total_gbps nic_protocol_cap_gbps burst single_flow_gbps
on_demand_per_hour weight_source_gbps offered_regions offered_az_ids
""".split())
_ROLE = frozenset("""
instance_type tp ep pp dp_attention replicas replicas_per_instance spot_fraction standby standby_market
market_mix
""".split())
_CANDIDATE = frozenset((*ROLES, "policy", "replace_at", "pd_ratio", "multi_instance", "variant",
                        "scheduler_profile", "policy_params"))


def _unknown(table, allowed, path):
    unknown = sorted(table.keys() - allowed)
    return f"{path}{unknown[0]} is outside the legacy allow-list" if unknown else None


def _values(value):
    if isinstance(value, dict) and "values" in value:
        return value["values"]
    return value if isinstance(value, list) else [value]


def legacy_market_counts(role, active_instances, *, mixed_standby=False):
    """Validate the explicit slot mix against the supported markets and active count."""
    if "market_mix" not in role:
        market = role.get("standby_market", "spot")
        if market not in MARKETS:
            return None
        return MarketCounts.from_fraction(active_instances, role.get("spot_fraction", 0.0),
                                          role.get("standby", 0), market, legacy=True)
    if {"spot_fraction", "standby", "standby_market"} & role.keys():
        return None
    mix = role["market_mix"]
    if not isinstance(mix, list):
        return None
    for entry in mix:
        if not isinstance(entry, dict) or set(entry) != {"slot", "market", "count"}:
            return None
        slot, market, count = entry["slot"], entry["market"], entry["count"]
        if slot not in ("active", "standby") or market not in MARKETS or type(count) is not int or count < 0:
            return None
    counts = MarketCounts.from_mix(mix)
    if counts.total("active") != active_instances or (not mixed_standby and len(counts.markets("standby")) > 1):
        return None
    return counts


def legacy_ineligibility(cell, provider, *, mixed_standby_roles=()):
    """The first reason a cell is outside §4.3, or None when the legacy proof applies.

    The shapes stage can pass unexpanded cell axes, which must all satisfy the proof.
    The main stage passes one resolved cell and analysis passes the saved run config.
    """
    outputs = cell.get("outputs", {})
    if outputs.get("fleet_mix") is True:
        return "outputs.fleet_mix requires real failure-free runs"
    if "subwindow_s" in outputs:
        return "outputs.subwindow_s requires real failure-free runs"
    network = cell.get("network", {})
    weight_source = network.get("weight_source")
    if weight_source is not None:
        for ws in _values(weight_source):
            if not isinstance(ws, dict):
                return "network.weight_source must be a table"
            if reason := _unknown(ws, {"per_client_gbps", "aggregate_gbps"}, "network.weight_source."):
                return reason
    env = cell.get("environment", {})
    for table, keys, prefix in ((cell, _TOP, ""), (env, _ENV, "environment."),
                                (cell.get("lifecycle", {}), _LIFECYCLE, "lifecycle."),
                                (cell.get("network", {}), _NETWORK, "network."),
                                (provider, _PROVIDER, "provider.")):
        if reason := _unknown(table, keys, prefix):
            return reason
    for table in (cell, env):
        if "pricing" in table:
            for pricing in _values(table["pricing"]):
                if pricing not in ("discount", {"model": "discount"}):
                    return f"pricing {pricing!r} is outside the legacy discount model"
    if any(v not in ("always", "windowed") for v in _values(env.get("availability", "windowed"))):
        return "environment.availability is outside the legacy models"
    if any(v != "event" for v in _values(env.get("availability_window_start", "event"))):
        return "environment.availability_window_start is outside the legacy default"
    if provider.get("schema") != "provider.v2":
        return "provider.schema must be provider.v2"
    billing = provider.get("billing", {})
    if reason := _unknown(billing, {"rules", "granularity_s", "minimum_s", "refund"}, "provider.billing."):
        return reason
    if billing.get("rules") != "aws_linux_v1" or billing.get("granularity_s") != 1:
        return "provider.billing must use aws_linux_v1 per-second billing"
    refund = billing.get("refund", {})
    if refund.get("kind") not in ("none", "provider_kill_within"):
        return "provider.billing.refund is outside the legacy rules"
    if reason := _unknown(refund, {"kind", "horizon_s"}, "provider.billing.refund."):
        return reason
    for section, keys in (("capacity", {"on_demand_guaranteed"}),
                          ("transfer", {"same_zone_per_gb", "cross_zone_per_gb_each_way",
                                        "inter_region_per_gb", "inter_region_pair_per_gb",
                                        "store_same_region_per_gb", "store_cross_region_per_gb",
                                        "store_cross_region_pair_per_gb"}),
                          ("notice", {"model", "lead_s", "p_zero", "action"})):
        if reason := _unknown(provider.get(section, {}), keys, f"provider.{section}."):
            return reason
    if float(provider.get("transfer", {}).get("store_same_region_per_gb", 0.0)) != 0.0:
        return "provider.transfer.store_same_region_per_gb changes single-zone weight-load billing"
    # The legacy proof assumes the AWS terms: with the guarantee the driver never refuses an on-demand launch.
    if provider.get("capacity", {}).get("on_demand_guaranteed", False):
        return "provider.capacity.on_demand_guaranteed changes launch eligibility"
    types = {}
    for item in provider.get("instance_type", []):
        if reason := _unknown(item, _TYPE, "provider.instance_type."):
            return reason
        types[item["name"]] = item

    search = cell.get("search", {})
    if reason := _unknown(search, _SEARCH, "search."):
        return reason
    for role in ROLES:
        if reason := _unknown(search.get(role, {}), _SEARCH_ROLE, f"search.{role}."):
            return reason
        if any(m not in MARKETS for m in _values(search.get(role, {}).get("standby_market", "spot"))):
            return f"search.{role}.standby_market is outside the legacy markets"
    alternatives = cell.get("robustness", {}).get("alternatives", {})
    if reason := _unknown(alternatives, {"victim", "availability", "rho", "notice_lead_s", "refund"},
                          "robustness.alternatives."):
        return reason
    if any(v not in ("always", "windowed") for v in _values(alternatives.get("availability", "windowed"))):
        return "robustness.alternatives.availability is outside the legacy models"
    candidate = cell.get("candidate", {})
    if reason := _unknown(candidate, _CANDIDATE, "candidate."):
        return reason
    for name in ROLES:
        if name not in candidate:
            continue
        role = candidate[name]
        if reason := _unknown(role, _ROLE, f"candidate.{name}."):
            return reason
        if role.get("standby_market", "spot") not in MARKETS:
            return f"candidate.{name}.standby_market is outside the legacy markets"
        if "market_mix" in role:
            gpus = types.get(role.get("instance_type"), {}).get("gpus", 0)
            layout = RoleLayout.from_role(role, gpus)
            if not layout.replicas_per_instance or legacy_market_counts(
                role, layout.instances_for_replicas(role.get("replicas", 0)),
                mixed_standby=name in mixed_standby_roles,
            ) is None:
                return f"candidate.{name}.market_mix is outside the legacy markets or slot counts"
    return None


def legacy_equivalent(cell, provider):
    return legacy_ineligibility(cell, provider) is None


rebill_eligible = legacy_equivalent
