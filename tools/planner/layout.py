"""Replica placement and resolved instance counts shared by planning and analysis."""

import math
from dataclasses import dataclass


def round_half_away(x: float) -> int:
    """Rust f64::round."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def realized_spot(instances: int, spot_fraction: float) -> int:
    return round_half_away(float(spot_fraction) * instances)


@dataclass(frozen=True)
class MarketCounts:
    """Instance counts keyed by (active or standby, market)."""

    counts: dict[tuple[str, str], int]

    @classmethod
    def from_mix(cls, mix: list) -> "MarketCounts":
        counts = {}
        for entry in mix:
            key = (entry["slot"], entry["market"])
            counts[key] = counts.get(key, 0) + entry["count"]
        return cls(counts)

    @classmethod
    def from_fraction(cls, instances: int, spot_fraction: float, standby: int, standby_market: str = "spot",
                      *, legacy: bool = False) -> "MarketCounts":
        # The legacy re-billing reader used floor(x + 0.5), which differs for negative x.
        spot = math.floor(float(spot_fraction) * instances + 0.5) if legacy else realized_spot(instances, spot_fraction)
        return cls({("active", "on_demand"): instances - spot, ("active", "spot"): spot,
                    ("standby", standby_market): standby})

    def count(self, slot: str, market: str) -> int:
        return self.counts.get((slot, market), 0)

    def total(self, slot: str) -> int:
        return sum(count for (kind, _), count in self.counts.items() if kind == slot)

    def markets(self, slot: str) -> list[str]:
        return [market for (kind, market), count in self.counts.items() if kind == slot and count]

    def table(self) -> list[dict]:
        return [dict(slot=slot, market=market, count=count)
                for (slot, market), count in self.counts.items() if count]


@dataclass(frozen=True)
class RoleLayout:
    """Homogeneous member slots, each with one TP group. Planner factories use one member."""

    tp: int
    ep: int
    pp: int
    replicas_per_instance: int
    instances_per_replica: int = 1
    markets: MarketCounts | None = None

    @property
    def gpus_per_replica(self) -> int:
        return self.tp * self.instances_per_replica

    @property
    def member_slots(self) -> range:
        return range(self.instances_per_replica)

    @classmethod
    def on_instance(cls, tp: int, ep: int, pp: int, gpus: int | None, rpi: int | None = None,
                    *, exact: bool = False) -> "RoleLayout":
        """Infer one-member packing. Exact mode uses zero to mark an invalid shape."""
        if rpi is None:
            if gpus is None:
                rpi = 1
            elif exact and tp < 1:
                rpi = 0
            else:
                rpi, spare = divmod(gpus, tp)
                if exact and spare:
                    rpi = 0
        return cls(tp, ep, pp, rpi)

    @classmethod
    def from_role(cls, role: dict, gpus: int | None = None, *, rpi: int | None = None) -> "RoleLayout":
        """Read packing from a saved role, honoring the historical override."""
        if rpi is None and role.get("replicas_per_instance"):
            rpi = int(role["replicas_per_instance"])
        return cls.on_instance(int(role.get("tp", 1)), int(role.get("ep", 1)), int(role.get("pp", 1)), gpus, rpi)

    def instances_for_replicas(self, replicas: int) -> int:
        """Count instances in full replica groups."""
        return replicas // self.replicas_per_instance * self.instances_per_replica

    def replicas_for_instances(self, instances: int) -> int:
        """Count replicas in full instance groups."""
        return instances // self.instances_per_replica * self.replicas_per_instance
