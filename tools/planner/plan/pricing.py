"""Resolve observed spot pricing before emitting executable run.v3 configs."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from functools import cache
import hashlib
from io import BytesIO
import json
import math
import re
from zoneinfo import ZoneInfo

from tools.common.keyhash import keyed_uniform

from ..ids import id_of, rep_seed
from ..legacy_pricing import read_provider
from .common import PlanError, resolve


UTC = timezone.utc
PACIFIC = ZoneInfo("America/Los_Angeles")
PERIODS = {"utc_hour": 3600, "quarter_hour": 900}


def utc(value):
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("price time must have a UTC offset")
    return stamp.astimezone(UTC)


@dataclass(frozen=True)
class Clock:
    name: str
    origin: datetime

    def floor(self, t):
        if self.name == "none":
            return t
        epoch_second = math.floor(self.origin.timestamp())
        fraction = self.origin.microsecond / 1e6
        second = epoch_second + math.floor(t + fraction)
        if self.name in PERIODS:
            period = PERIODS[self.name]
            boundary = second // period * period
        else:
            day = datetime.fromtimestamp(second, PACIFIC).date()
            boundary = datetime.combine(day, time.min, PACIFIC).timestamp()
        return boundary - epoch_second - fraction

    def ceil(self, t):
        lo = self.floor(t)
        if self.name == "none" or lo >= t:
            return lo
        if self.name in PERIODS:
            return lo + PERIODS[self.name]
        day = (self.origin + timedelta(seconds=lo)).astimezone(PACIFIC).date()
        return (datetime.combine(day + timedelta(days=1), time.min, PACIFIC) - self.origin).total_seconds()


def union_starts(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            left, right = merged[-1]
            merged[-1] = (left, max(right, hi))
        else:
            merged.append((lo, hi))
    return merged


def intersect(a, b):
    """Intersection of two sorted disjoint interval unions, ignoring zero mass."""
    i = j = 0
    result = []
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            result.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return result


def admissible_starts(clock, pools, horizon, window=None):
    if not math.isfinite(horizon) or horizon <= 0:
        raise PlanError("pricing requires a finite positive simulation horizon")
    lower, upper = window if window is not None else (-math.inf, math.inf)
    result = [(lower, upper - horizon)] if lower < upper - horizon else []
    for key, (series, coverage) in sorted(pools.items()):
        predecessor = series[0][0]
        # R1 requires a single original coverage interval to contain the billed
        # window. Union the possible starts only after applying that constraint.
        openings = [(max(clock.ceil(lo), lower), min(hi, upper))
                    for lo, hi, _ in coverage]
        eligible = [(lo, hi - horizon) for lo, hi in openings if lo < hi - horizon]
        with_predecessor = [(max(lo, predecessor), hi) for lo, hi in eligible if predecessor < hi]
        if (eligible and not with_predecessor) or (
                any(lo < hi for lo, hi in openings)
                and all(predecessor >= hi for lo, hi in openings if lo < hi)):
            raise PlanError(f"price_no_predecessor: {key} has no covered billing opening")
        result = intersect(result, union_starts(with_predecessor))
    if not result or not math.isfinite(math.fsum(hi - lo for lo, hi in result)):
        raise PlanError("price_no_admissible_start: no positive-length covered start interval")
    return result


def draw_start(clock, starts, seed):
    distance = keyed_uniform(seed, ["price_t0"]) * math.fsum(hi - lo for lo, hi in starts)
    for i, (lo, hi) in enumerate(starts):
        length = hi - lo
        if distance < length or i == len(starts) - 1:
            # TOML timestamps from Python have microsecond resolution. Round inside
            # the selected interval so rounding never crosses a coverage endpoint.
            first, last = math.ceil(lo * 1e6), math.ceil(hi * 1e6) - 1
            if first > last:
                raise PlanError("price_no_admissible_start: selected interval has no representable UTC start")
            tick = min(last, max(first, round((lo + distance) * 1e6)))
            return clock.origin + timedelta(microseconds=tick)
        distance -= length


def billed_segments(series, lo, hi):
    index = bisect_right(series, (lo, math.inf)) - 1
    if index < 0:
        raise PlanError("price_no_predecessor: no price at the cost window opening")
    while lo < hi:
        end = min(hi, series[index + 1][0]) if index + 1 < len(series) else hi
        yield lo, end, series[index][1]
        lo = end
        index += 1


def calendar_rate(clock, key, series, coverage, window, stat):
    lo, hi = window
    boundary = clock.floor(lo)
    if series[0][0] > boundary:
        raise PlanError(f"price_no_predecessor: {key} at billing boundary {boundary}")
    if not any(a <= boundary and hi <= b for a, b, _ in coverage):
        raise PlanError(f"price_window_uncovered: {key} over [{boundary}, {hi})")
    segments = list(billed_segments(series, lo, hi))
    if stat == "median":
        total = 0.0
        for a, b, rate in sorted(segments, key=lambda segment: segment[2]):
            total += b - a
            if total >= (hi - lo) / 2:
                return rate
    return math.fsum((b - a) * rate for a, b, rate in segments) / (hi - lo)


def start_averaged_rate(series, starts, window):
    """Integrate the convolution of two uniform windows against billed price steps."""
    w0, w1 = window
    terms = []
    for lo, hi in starts:
        knots = sorted((lo + w0, lo + w1, hi + w0, hi + w1))
        for x, y in zip(knots, knots[1:]):
            for a, b, rate in billed_segments(series, x, y):
                # At absolute time t the weight is the measure of starts whose
                # cost window contains t. It is linear between adjacent knots.
                wa = max(0, min(hi, a - w0) - max(lo, a - w1))
                wb = max(0, min(hi, b - w0) - max(lo, b - w1))
                terms.append((b - a) * (wa + wb) / 2 * rate)
    return math.fsum(terms) / (math.fsum(hi - lo for lo, hi in starts) * (w1 - w0))


@dataclass
class PriceEvidence:
    refs: dict
    clock: Clock
    az_map: dict
    provider: str
    rows: dict
    coverage: dict

    @classmethod
    def load(cls, paths):
        refs = {}
        blobs = {}
        for field, path in zip(("rows", "meta", "coverage"), paths, strict=True):
            blobs[field] = path.read_bytes()
            refs[field] = {"path": str(path), "sha256": hashlib.sha256(blobs[field]).hexdigest()}
        meta, report = (json.loads(blobs[field]) for field in ("meta", "coverage"))
        if (meta["schema"] != "prices.spot.v1" or report["schema"] != "prices.coverage.v1"
                or meta["currency"] != "USD" or meta["unit"] != "per_instance_hour"
                or report.get("market", "spot") != "spot"
                or ("region" in report and meta["region"] != report["region"])
                or meta["clock"] not in (*PERIODS, "none", "day_us_pacific")):
            raise ValueError("invalid spot price schema, market or billed clock")
        clock = Clock(meta["clock"], utc(meta["t0_utc"]))
        az_map = meta.get("az_map", {})

        if not isinstance(az_map, dict) or any(not isinstance(zone, str) for zone in az_map.values()):
            raise ValueError("expected string AZ mapping")

        def key(entry):
            pool_type, zone = entry["pool_type"], entry["zone"]
            if any(not isinstance(part, str) or not part or "|" in part for part in (pool_type, zone)):
                raise ValueError("invalid price pool type or zone")
            return pool_type, az_map.get(zone, zone)

        def row_object(fields):
            row = dict(fields)
            if len(row) != len(fields):
                raise ValueError("duplicate spot observation field")
            return row

        rows = defaultdict(list)
        previous = {}
        for line in BytesIO(blobs["rows"]):
            row = json.loads(line.decode("utf-8"), object_pairs_hook=row_object)
            if not isinstance(row, dict) or row.keys() != {"pool_type", "zone", "t_s", "usd_per_hour"}:
                raise ValueError("invalid spot observation fields")
            pool = key(row)
            t, rate = row["t_s"], row["usd_per_hour"]
            if type(t) not in (int, float) or type(rate) not in (int, float):
                raise ValueError(f"invalid spot observation for {pool}: expected numeric timestamp and rate")
            t, rate = float(t), float(rate)
            if not (math.isfinite(t) and math.isfinite(rate) and rate >= 0):
                raise ValueError(f"invalid spot observation for {pool}")
            if pool in previous and (t <= previous[pool][0] or rate == previous[pool][1]):
                raise ValueError(f"expected increasing timestamps and changed prices for {pool}")
            previous[pool] = t, rate
            at = clock.ceil(t)
            if rows[pool] and rows[pool][-1][0] == at:
                rows[pool].pop()
            rows[pool].append((at, rate))
        coverage = {}
        for entry in report["coverage"]:
            pool = key(entry)
            spans = [(i["start_s"], i["end_s"], i["end_inclusive"]) for i in entry["intervals"]]
            if pool in coverage or any(not (type(lo) in (int, float) and type(hi) in (int, float)
                                           and isinstance(closed, bool)
                                           and math.isfinite(lo) and math.isfinite(hi) and lo <= hi)
                                       for lo, hi, closed in spans):
                raise ValueError(f"invalid price coverage intervals for {pool}")
            coverage[pool] = spans
        return cls(refs, clock, az_map, meta["provider"], dict(rows), coverage)

    def pools(self, universe):
        known_zones = set(self.az_map) | set(self.az_map.values()) | {zone for _, zone in self.rows}
        pools = {}
        for pool in sorted(universe):
            instance, zone, market = pool.split("|")
            if market != "spot":
                continue
            literal_aws_id = self.provider == "aws" and re.fullmatch(r"[a-z0-9]+-az[0-9]+", zone)
            if (self.az_map or self.provider == "aws") and zone not in known_zones and not literal_aws_id:
                raise PlanError(f"price_az_unmapped: {zone} for {pool}")
            key = instance, self.az_map.get(zone, zone)
            if key not in self.rows or key not in self.coverage:
                raise PlanError(f"price_pool_missing: {'|'.join(key)}")
            pools["|".join(key)] = self.rows[key], self.coverage[key]
        return pools


def price_paths(declaration, opts):
    rows = resolve(opts, declaration["rows"])
    # P1 names sidecars after the complete rows filename.
    return (rows, *(resolve(opts, declaration[field]) if field in declaration
                    else rows.with_name(f"{rows.name}.{field}.json") for field in ("meta", "coverage")))


def calendar_window(declaration, clock):
    lo, hi = ((utc(declaration[field]) - clock.origin).total_seconds()
              for field in ("start_utc", "end_utc"))
    if lo >= hi:
        raise ValueError("pricing requires start_utc < end_utc")
    return lo, hi


def resolve_pricing(cells, spec, opts, universe, horizon_and_window):
    """Resolve cell policies and one absolute start per rep for each paired block."""
    blocks = defaultdict(list)
    baselines = {cell.key: cell for cell in cells if not cell.alt and "pricing" in cell.environment}
    evidence_cache = {}
    provider_for_cell = cache(read_provider)
    discounts = defaultdict(list)
    for cell in cells:
        declaration = cell.environment.get("pricing")
        if declaration is None:
            continue
        baseline = baselines.get(cell.headline, cell) if cell.alt else cell
        scenario = baseline.sections(False)
        scenario["environment"].pop("pricing")
        scenario["environment"].pop("discount", None)
        if baseline.load is not None:
            scenario["frontier"] = baseline.load
        scenario_id = id_of(scenario)
        if declaration in ("discount", {"model": "discount"}):
            discounts[scenario_id].append(cell)
            continue
        try:
            model = declaration["model"]
            exposure = declaration.get("exposure", "calendar")
            if model not in ("trace", "pool_constant") or exposure not in ("calendar", "start_averaged"):
                raise ValueError("expected trace or pool_constant with calendar or start_averaged exposure")
            if "window_id" in declaration and (not isinstance(declaration["window_id"], str)
                                                 or declaration["window_id"].startswith("start_averaged:")):
                raise ValueError("expected a string window_id without the reserved start_averaged: prefix")
            if model == "trace" and "exposure" in declaration:
                raise ValueError("exposure applies only to pool_constant")
            allowed = {"model", "rows", "meta", "coverage", "window_id", "start_utc", "end_utc",
                       "quantize", "stat", "exposure"}
            if declaration.keys() - allowed:
                raise ValueError(f"unknown pricing fields {sorted(declaration.keys() - allowed)}")
            paths = price_paths(declaration, opts)
            if paths not in evidence_cache:
                evidence_cache[paths] = PriceEvidence.load(paths)
            evidence = evidence_cache[paths]
            provider = provider_for_cell(cell.provider)["name"]
            if evidence.provider != provider:
                raise PlanError(f"price_provider_mismatch: pricing cell {cell.key} has evidence for "
                                f"{evidence.provider!r} but uses provider {provider!r}")
            if declaration.get("quantize", evidence.clock.name) != evidence.clock.name:
                raise ValueError("pricing.quantize disagrees with price metadata clock")
            has_bounds = "start_utc" in declaration or "end_utc" in declaration
            window = calendar_window(declaration, evidence.clock) if has_bounds else None
            if model == "pool_constant" and exposure == "calendar" and window is None:
                raise ValueError("calendar pool_constant requires start_utc and end_utc")
            horizon, cost_window = horizon_and_window(cell)
            # Calendar controls average the pinned window. In a paired block that
            # same window limits trace starts and the uniform start distribution.
            blocks[paths, window, scenario_id].append((cell, declaration, evidence, horizon, cost_window))
        except (KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
            raise PlanError(f"pricing cell {cell.key}: {exc}") from exc

    for (_, window, scenario_id), entries in blocks.items():
        evidence = entries[0][2]
        pools = evidence.pools(universe)
        paired = any(d["model"] == "trace" or d.get("exposure") == "start_averaged" for _, d, *_ in entries)
        controls = discounts.get(scenario_id, ()) if paired else ()
        horizon = max([entry[3] for entry in entries] + [horizon_and_window(c)[0] for c in controls])
        starts = admissible_starts(evidence.clock, pools, horizon, window) if paired else []
        runs = spec["runs"]
        seed_base = int(runs.get("seed_base", 0))
        n_sel, n_ho = int(runs.get("n_selection", 1)), int(runs.get("n_heldout", 0))
        # Event arms may use rep n_selection even if the heldout split is empty.
        extra_rep = int("event_conditioned" in runs["modes"] and n_ho == 0)
        t0_by_rep = {rep: draw_start(evidence.clock, starts, rep_seed(seed_base, rep))
                     for rep in range(n_sel + n_ho + extra_rep)} if paired else {}
        for cell in controls:
            if cell.price_starts and cell.price_starts != t0_by_rep:
                raise PlanError(f"pricing cell {cell.key}: discount matches multiple distinct start draws")
            cell.resolved_pricing = {"model": "discount"}
            cell.price_starts = t0_by_rep
        for cell, d, _, _, cost_window in entries:
            model = d["model"]
            pricing = dict(model=model, quantize=evidence.clock.name, **evidence.refs)
            if model == "pool_constant":
                stat = d.get("stat", "duration_weighted_mean")
                if stat not in ("duration_weighted_mean", "median"):
                    raise PlanError(f"pricing: unsupported pool_constant stat {stat!r}")
                averaged = d.get("exposure") == "start_averaged"
                if averaged:
                    if stat != "duration_weighted_mean" or cost_window is None or not (
                            0 <= cost_window[0] < cost_window[1] <= horizon):
                        raise PlanError("pricing: start_averaged requires one fixed cost window and a mean")
                    rates = {key: start_averaged_rate(series, starts, cost_window)
                             for key, (series, _) in pools.items()}
                else:
                    rates = {key: calendar_rate(evidence.clock, key, series, coverage, window, stat)
                             for key, (series, coverage) in pools.items()}
                pricing.update(stat=stat, spot_usd_per_hour=rates)
                label = d.get("window_id")
                if label is None and window is not None:
                    label = "/".join((evidence.clock.origin + timedelta(seconds=t)).isoformat() for t in window)
                if averaged:
                    pricing["window_id"] = "start_averaged:" + (label or "")
                elif label is not None:
                    pricing["window_id"] = label
            elif "stat" in d:
                raise PlanError("pricing: stat applies only to pool_constant")
            elif "window_id" in d:
                pricing["window_id"] = d["window_id"]
            cell.resolved_pricing = pricing
            cell.price_starts = t0_by_rep
