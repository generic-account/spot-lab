"""Normalize price observations to deterministic JSONL and provenance sidecars."""

import argparse
import hashlib
import json
import math
import os
import shlex
from collections import defaultdict
from pathlib import Path

from . import price_sources as sources

SPOT_SCHEMA = "prices.spot.v1"
OD_SCHEMA = "prices.on_demand.v1"
REPORT_GAP_S = 12 * 3600
ARCHIVE_CADENCE_LIMIT_S = 24 * 3600

ADAPTERS = {
    "zenodo": (sources.zenodo, "aws", "utc_hour", {"spot"}),
    "aws-history": (sources.aws_history, "aws", "utc_hour", {"spot"}),
    "skypilot": (sources.skypilot, "aws", "utc_hour", {"spot", "on-demand"}),
    "azure-retail": (sources.azure, "azure", "none", {"spot", "on-demand"}),
    "gcp-history": (sources.gcp, "gcp", "day_us_pacific", {"spot"}),
    "aws-od": (sources.aws_od, "aws", "none", {"on-demand"}),
}


def price_number(value):
    if isinstance(value, bool):
        raise ValueError(f"invalid hourly USD price: {value!r}")
    price = float(value)
    if not math.isfinite(price) or price < 0:
        raise ValueError(f"invalid hourly USD price: {value!r}")
    return price or 0.0


def validate_rows(rows):
    """Validate parsed v1 rows, including order and change-only semantics."""
    previous = {}
    for row in rows:
        pool = row["pool_type"], row["zone"]
        stamp, price = row["t_s"], row["usd_per_hour"]
        if not all(isinstance(part, str) and part for part in pool):
            raise ValueError("empty or invalid pool key")
        if type(stamp) not in (int, float) or not math.isfinite(stamp):
            raise ValueError(f"invalid relative time for {pool}: {stamp!r}")
        if type(price) not in (int, float):
            raise ValueError(f"price must be a JSON number for {pool}")
        price_number(price)
        if pool in previous:
            last_stamp, last_price = previous[pool]
            if stamp <= last_stamp or price == last_price:
                raise ValueError(f"unordered or redundant price step for {pool} at {stamp}")
        previous[pool] = stamp, price


def merge_intervals(intervals):
    merged = []
    for start, end, inclusive in intervals:
        if merged and start <= merged[-1]["end_s"]:
            last = merged[-1]
            if (end, inclusive) > (last["end_s"], last["end_inclusive"]):
                last.update(end_s=end, end_inclusive=inclusive)
        else:
            merged.append(dict(start_s=start, end_s=end, end_inclusive=inclusive))
    return merged


def compile_prices(observations, args):
    """Compute evidence coverage from original records before deduplicating steps."""
    pools = defaultdict(dict)
    for pool_type, zone, stamp, price, end in observations:
        start_s = (stamp - args.t0_utc).total_seconds()
        end_s = (end - args.t0_utc).total_seconds() if end is not None else None
        if end_s is not None and end_s <= start_s:
            raise ValueError(f"empty or inverted effective interval for {(pool_type, zone)}")
        pool = pools[pool_type, zone]
        point = price_number(price), end_s
        if start_s in pool and point != pool[start_s]:
            raise ValueError(f"conflicting prices or intervals for {(pool_type, zone)} at {stamp}")
        pool[start_s] = point
    if not pools:
        raise ValueError("no price observations matched the input filters")

    rows = []
    coverage = []
    for (pool_type, zone), points in sorted(pools.items()):
        starts = sorted(points)
        intervals = []
        observation_gaps = []
        last_price = None
        for index, start in enumerate(starts):
            price, end = points[start]
            previous = starts[index - 1] if index else None
            if end is not None:
                if index and start < points[previous][1]:
                    raise ValueError(f"overlapping effective intervals for {(pool_type, zone)}")
                intervals.append((start, end, False))
                if index:
                    observation_gaps.append((points[previous][1], start))
            else:
                if index:
                    observation_gaps.append((previous, start))
                left = start
                if (args.adapter == "zenodo" and index
                        and start - previous <= ARCHIVE_CADENCE_LIMIT_S):
                    left = previous
                intervals.append((left, start, True))
            if price != last_price:
                rows.append(dict(pool_type=pool_type, zone=zone, t_s=start, usd_per_hour=price))
                last_price = price

        if args.history_start is not None:
            lo = (args.history_start - args.t0_utc).total_seconds()
            hi = (args.history_end - args.t0_utc).total_seconds()
            if starts[-1] > hi or sum(start < lo for start in starts) > 1:
                raise ValueError("AWS history records fall outside the declared query bounds")
            intervals = [(max(lo, starts[0]), hi, True)]
            observation_gaps = []

        merged = merge_intervals(intervals)
        span = merged[-1]["end_s"] - merged[0]["start_s"]
        coverage.append(dict(
            pool_type=pool_type, zone=zone,
            first_observation_s=starts[0], last_observation_s=starts[-1],
            span_s=span, observation_count=len(starts),
            records_per_day=len(starts) * 86400 / span if span else None,
            max_gap_s=max((end - start for start, end in observation_gaps), default=0.0),
            gaps_over_12h=[
                dict(start_s=start, end_s=end, duration_s=end - start)
                for start, end in observation_gaps if end - start > REPORT_GAP_S
            ],
            intervals=merged,
        ))
    validate_rows(rows)
    return rows, coverage


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_line(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"


def ingest(args):
    reader, provider, clock, markets = ADAPTERS[args.adapter]
    if args.market not in markets:
        raise ValueError(f"{args.adapter} does not supply {args.market} prices")
    if args.market == "on-demand":
        clock = "none"
    if args.az_map and provider != "aws":
        raise ValueError("AZ name to ID maps are used only for AWS")
    mapping = sources.read_az_map(args.az_map, args.region)
    if provider == "aws" and args.market == "spot":
        if not args.az_prefix:
            raise ValueError("AWS Spot requires --az-prefix (e.g. use1 for us-east-1)")
        for zone_id in mapping.values():
            sources.aws_zone(None, zone_id, mapping, args.az_prefix)
    if args.adapter == "aws-od" and not args.location:
        raise ValueError("aws-od requires the feed's --location label")
    if args.history_start is not None or args.history_end is not None:
        if (args.adapter != "aws-history" or args.history_start is None
                or args.history_end is None or args.history_start >= args.history_end
                or args.history_end > args.fetched):
            raise ValueError("both ordered history bounds are required for an AWS history query")
    stats_path = Path(str(args.output) + ".coverage.json")
    meta_path = Path(str(args.output) + ".meta.json")
    input_paths = [args.input]
    if args.az_map:
        input_paths.append(args.az_map)
    if args.adapter == "skypilot":
        snapshots = [
            args.input.parent / entry["file"]
            for entry in sources.read_json(args.input)["snapshots"]
        ]
        input_paths.extend(snapshots)
    for output in (args.output, meta_path, stats_path):
        for path in input_paths:
            if output.resolve() == path.resolve() or (
                output.exists() and path.exists() and os.path.samefile(output, path)
            ):
                raise ValueError(f"output would overwrite input: {path}")
    rows, coverage = compile_prices(reader(args.input, args, mapping), args)
    recipe = [
        "python", "-m", "tools.adapters.spot_prices", args.adapter, "INPUT", "OUTPUT",
        "--region", args.region, "--market", args.market, "--t0-utc", args.t0_utc.isoformat(),
        "--fetched", args.fetched.isoformat(), "--source", args.source,
        "--archive-version", args.archive_version,
    ]
    if args.az_map:
        recipe += ["--az-map", "AZ_MAP"]
    if args.az_prefix:
        recipe += ["--az-prefix", args.az_prefix]
    if args.location:
        recipe += ["--location", args.location]
    if args.history_start:
        recipe += ["--history-start", args.history_start.isoformat(),
                   "--history-end", args.history_end.isoformat()]
    for pool_type in sorted(set(args.instance_type)):
        recipe += ["--instance-type", pool_type]
    meta = dict(
        schema=SPOT_SCHEMA if args.market == "spot" else OD_SCHEMA,
        provider=provider, region=args.region, source=args.source,
        archive_version=args.archive_version, source_sha256=sha256(args.input),
        extraction_recipe=shlex.join(recipe), clock=clock, az_map=mapping,
        fetched=args.fetched.isoformat(), t0_utc=args.t0_utc.isoformat(),
        currency="USD", unit="per_instance_hour", coverage=coverage,
    )
    if args.adapter == "skypilot":
        meta["snapshot_sha256"] = [sha256(path) for path in snapshots]
    report = dict(schema="prices.coverage.v1", region=args.region,
                  report_gap_threshold_s=REPORT_GAP_S, coverage=coverage)
    if args.adapter == "zenodo":
        meta["coverage_join_limit_s"] = ARCHIVE_CADENCE_LIMIT_S
        report["coverage_join_limit_s"] = ARCHIVE_CADENCE_LIMIT_S
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(map(json_line, rows))
    meta_path.write_text(json_line(meta), encoding="utf-8")
    stats_path.write_text(json_line(report), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", choices=ADAPTERS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--region", required=True)
    parser.add_argument("--market", choices=("spot", "on-demand"), default="spot")
    parser.add_argument("--source", required=True, help="source URL or archive identifier")
    parser.add_argument("--archive-version", required=True, help="immutable record, commit or export ID")
    parser.add_argument("--fetched", type=sources.utc, required=True)
    parser.add_argument("--t0-utc", type=sources.utc, required=True)
    parser.add_argument("--az-map", type=Path)
    parser.add_argument("--az-prefix", help="AWS region prefix as used in global AZ IDs")
    parser.add_argument("--instance-type", action="append", default=[])
    parser.add_argument("--location", help="AWS EC2 on-demand feed region label")
    parser.add_argument("--history-start", type=sources.utc)
    parser.add_argument("--history-end", type=sources.utc)
    args = parser.parse_args(argv)
    try:
        ingest(args)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
