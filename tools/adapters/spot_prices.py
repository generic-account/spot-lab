"""Normalize price observations to deterministic JSONL and provenance sidecars."""

import argparse
import hashlib
import json
import math
import os
import shlex
import tempfile
from bisect import bisect_left
from collections import Counter, defaultdict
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


OBSERVATION_SEMANTICS = {
    "zenodo": "change_only",
    "aws-history": "change_only",
    "skypilot": "poll",
    "azure-retail": "poll",
    "gcp-history": "change_only",
    "aws-od": "poll",
}
ZENODO_LIMITATION = (
    "Gap flags alone are not evidence of missing data. Regional silence flags "
    "possible archive holes. Monthly files have no carried-in predecessor."
)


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


def gap(start, end):
    return dict(start_s=start, end_s=end, duration_s=end - start)


def regional_cadence(args):
    times = sorted((stamp - args.t0_utc).total_seconds() for stamp in args.region_record_times)
    lo = (args.archive_start - args.t0_utc).total_seconds()
    hi = (args.archive_end - args.t0_utc).total_seconds()
    gaps = [gap(start, end) for start, end in zip([lo, *times], [*times, hi])
            if end - start > ARCHIVE_CADENCE_LIMIT_S]
    segments = []
    for stamp in times:
        if segments and stamp - segments[-1][1] <= ARCHIVE_CADENCE_LIMIT_S:
            segments[-1][1] = stamp
        else:
            segments.append([stamp, stamp])
    return segments, dict(distinct_timestamp_count=len(times), possible_archive_holes=gaps)


def compile_prices(observations, args):
    """Compute evidence coverage from original records before deduplicating steps."""
    pools = defaultdict(dict)
    for pool_type, zone, stamp, price, end in observations:
        start_s = (stamp - args.t0_utc).total_seconds()
        end_s = (end - args.t0_utc).total_seconds() if end is not None else None
        if end_s is not None and end_s <= start_s:
            raise ValueError(f"empty or inverted effective interval for {(pool_type, zone)}")
        pool = pools[pool_type, zone]
        numeric_price = price_number(price)
        if numeric_price == 0:
            args.warnings["zero_prices"] += 1
        point = numeric_price, end_s
        if start_s in pool and point != pool[start_s]:
            raise ValueError(f"conflicting prices or intervals for {(pool_type, zone)} at {stamp}")
        pool[start_s] = point
    if not pools:
        raise ValueError("no price observations matched the input filters")

    cadence = None
    if args.adapter == "zenodo":
        segments, cadence = regional_cadence(args)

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
                intervals.append((start, start, True))
            if price != last_price:
                rows.append(dict(pool_type=pool_type, zone=zone, t_s=start, usd_per_hour=price))
                last_price = price

        no_predecessor = None
        if args.adapter == "zenodo":
            intervals = []
            for left, right in segments:
                index = bisect_left(starts, left)
                if index < len(starts) and starts[index] <= right:
                    intervals.append((starts[index], right, True))
            lo = (args.archive_start - args.t0_utc).total_seconds()
            if starts[0] > lo:
                no_predecessor = gap(lo, starts[0])

        if args.history_start is not None:
            lo = (args.history_start - args.t0_utc).total_seconds()
            hi = (args.history_end - args.t0_utc).total_seconds()
            if starts[-1] > hi or sum(start < lo for start in starts) > 1:
                raise ValueError("AWS history records fall outside the declared query bounds")
            intervals = [(max(lo, starts[0]), hi, True)]
            observation_gaps = []
            if starts[0] > lo:
                no_predecessor = gap(lo, starts[0])

        merged = merge_intervals(intervals)
        span = merged[-1]["end_s"] - merged[0]["start_s"]
        gaps = []
        for start, end in observation_gaps:
            if end - start <= REPORT_GAP_S:
                continue
            item = gap(start, end)
            if args.adapter == "zenodo":
                covered = any(i["start_s"] <= start and end <= i["end_s"] for i in merged)
                if not covered:
                    item["classification"] = "possible_archive_hole"
                elif points[start][0] == points[end][0]:
                    item["classification"] = "stable_price"
                else:
                    item["classification"] = "change_with_regional_records"
            gaps.append(item)
        coverage.append(dict(
            pool_type=pool_type, zone=zone,
            first_observation_s=starts[0], last_observation_s=starts[-1],
            span_s=span, observation_count=len(starts),
            records_per_day=len(starts) * 86400 / span if span else None,
            max_gap_s=max((end - start for start, end in observation_gaps), default=0.0),
            gaps_over_12h=gaps,
            no_predecessor=no_predecessor,
            intervals=merged,
        ))
    validate_rows(rows)
    return rows, coverage, cadence


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_line(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"


def atomic_write(path, lines):
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.writelines(lines)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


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
        if args.adapter == "zenodo":
            mapping = {name: zone for name, zone in mapping.items()
                       if sources.regional_az(zone, args.az_prefix)}
    if args.adapter == "aws-od" and not args.location:
        raise ValueError("aws-od requires the feed's --location label")
    if args.history_start is not None or args.history_end is not None:
        if (args.adapter != "aws-history" or args.history_start is None
                or args.history_end is None or args.history_start >= args.history_end
                or args.history_end > args.fetched):
            raise ValueError("both ordered history bounds are required for an AWS history query")
    if args.adapter == "zenodo" or args.archive_start or args.archive_end:
        if (args.adapter != "zenodo" or args.archive_start is None
                or args.archive_end is None or args.archive_start >= args.archive_end
                or args.archive_end > args.fetched):
            raise ValueError("Zenodo requires both ordered --archive-start and --archive-end bounds")
    source_digest = sha256(args.input)
    if args.expect_sha256 and source_digest != args.expect_sha256.lower():
        raise ValueError(f"input SHA-256 mismatch: expected {args.expect_sha256}, got {source_digest}")
    args.warnings = Counter(zero_prices=0, future_dated_azure_meters=0)
    args.region_record_times = set()
    stats_path = Path(str(args.output) + ".coverage.json")
    meta_path = Path(str(args.output) + ".meta.json")
    input_paths = [args.input]
    if args.az_map:
        input_paths.append(args.az_map)
    if args.adapter == "skypilot":
        snapshots = sources.read_json(args.input)["snapshots"]
        snapshot_paths = [args.input.parent / entry["file"] for entry in snapshots]
        input_paths.extend(snapshot_paths)
    for output in (args.output, meta_path, stats_path):
        for path in input_paths:
            if output.resolve() == path.resolve() or (
                output.exists() and path.exists() and os.path.samefile(output, path)
            ):
                raise ValueError(f"output would overwrite input: {path}")
    rows, coverage, cadence = compile_prices(reader(args.input, args, mapping), args)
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
    if args.archive_start:
        recipe += ["--archive-start", args.archive_start.isoformat(),
                   "--archive-end", args.archive_end.isoformat()]
    if args.expect_sha256:
        recipe += ["--expect-sha256", args.expect_sha256]
    for pool_type in sorted(set(args.instance_type)):
        recipe += ["--instance-type", pool_type]
    meta = dict(
        schema=SPOT_SCHEMA if args.market == "spot" else OD_SCHEMA,
        provider=provider, region=args.region, source=args.source,
        archive_version=args.archive_version, source_sha256=source_digest,
        extraction_recipe=shlex.join(recipe), clock=clock, az_map=mapping,
        fetched=args.fetched.isoformat(), t0_utc=args.t0_utc.isoformat(),
        currency="USD", unit="per_instance_hour",
    )
    join_rule = {
        "zenodo": "carry_from_pool_record_within_regional_cadence_segment",
        "aws-history": "carry_within_query_bounds" if args.history_start else "points_only",
        "gcp-history": "explicit_half_open_intervals",
    }.get(args.adapter, "points_only")
    details = dict(
        observation_semantics=OBSERVATION_SEMANTICS[args.adapter], join_rule=join_rule,
        market=args.market, coverage=coverage, warnings=dict(args.warnings),
        **{name: getattr(args, name).isoformat() if getattr(args, name) else None
           for name in ("history_start", "history_end", "archive_start", "archive_end")},
    )
    if cadence is not None:
        details.update(coverage_join_limit_s=ARCHIVE_CADENCE_LIMIT_S,
                       coverage_limitation=ZENODO_LIMITATION, regional_cadence=cadence)
    recipe_hash = hashlib.sha256()
    for path in (Path(__file__), Path(sources.__file__)):
        recipe_hash.update(bytes.fromhex(sha256(path)))
    meta.update(details, location=args.location, recipe_code_sha256=recipe_hash.hexdigest(),
                input_files=[path.name for path in input_paths])
    if args.az_map:
        meta["az_map_sha256"] = sha256(args.az_map)
    if args.adapter == "skypilot":
        meta["snapshot_sha256"] = [
            dict(file=entry["file"], observed_at=sources.utc(entry["observed_at"]).isoformat(),
                 sha256=sha256(path))
            for entry, path in zip(snapshots, snapshot_paths)
        ]
    report = dict(schema="prices.coverage.v1", region=args.region,
                  report_gap_threshold_s=REPORT_GAP_S, **details)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, map(json_line, rows))
    atomic_write(meta_path, [json_line(meta)])
    atomic_write(stats_path, [json_line(report)])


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
    parser.add_argument("--archive-start", type=sources.utc, help="inclusive Zenodo file start")
    parser.add_argument("--archive-end", type=sources.utc, help="exclusive Zenodo file end")
    parser.add_argument("--expect-sha256", help="verify the original input bytes before ingestion")
    args = parser.parse_args(argv)
    try:
        ingest(args)
    except (ValueError, KeyError, TypeError, OSError, AttributeError, IndexError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
