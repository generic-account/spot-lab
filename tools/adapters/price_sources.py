"""Input readers for regional cloud price exports."""

import csv
import gzip
import json
import re
import subprocess
from contextlib import contextmanager
from datetime import datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


def utc(value):
    if not isinstance(value, str) or "T" not in value:
        raise ValueError(f"expected an ISO timestamp with an offset: {value!r}")
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError(f"timestamp lacks an offset: {value}")
    return stamp.astimezone(timezone.utc)


@contextmanager
def open_text(path):
    if path.suffix == ".zst":
        with subprocess.Popen(
            ["zstd", "-dc", "--", str(path)], stdout=subprocess.PIPE,
            text=True, encoding="utf-8",
        ) as process:
            try:
                yield process.stdout
            except BaseException:
                process.kill()
                raise
            if process.wait() != 0:
                raise ValueError(f"zstd could not decode {path}")
        return

    with path.open("rb") as source:
        compressed = source.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8", newline="") as source:
        yield source


def read_json(path):
    with open_text(path) as source:
        return json.load(source)


def read_az_map(path, region):
    mapping = read_json(path) if path else {}
    if isinstance(mapping, dict) and "AvailabilityZones" in mapping:
        entries = mapping["AvailabilityZones"]
        mapping = {}
        for entry in entries:
            if entry["RegionName"] == region:
                name, zone_id = entry["ZoneName"], entry["ZoneId"]
                if name in mapping and mapping[name] != zone_id:
                    raise ValueError(f"conflicting AZ ID for {name}")
                mapping[name] = zone_id
    if not isinstance(mapping, dict) or any(
        not isinstance(name, str) or not name or not isinstance(zone_id, str) or not zone_id
        for name, zone_id in mapping.items()
    ):
        raise ValueError("expected an AZ name to AZ ID mapping")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("AZ map must be one-to-one")
    return mapping


def aws_zone(name, zone_id, mapping, prefix):
    if name in mapping:
        if zone_id and zone_id != mapping[name]:
            raise ValueError(f"conflicting AZ ID for {name}")
        zone_id = mapping[name]
    if not zone_id or not zone_id.startswith(prefix + "-"):
        raise ValueError(f"unknown or out-of-region AWS AZ: {name or zone_id}")
    return zone_id


def regional_az(zone_id, prefix):
    return re.fullmatch(re.escape(prefix) + r"-az[0-9]+", zone_id) is not None


def zenodo_records(path, args, mapping):
    mapped_ids = set(mapping.values())
    with open_text(path) as source:
        for line in csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE):
            if not line:
                continue
            zone, pool, product, price, stamp = line
            if not regional_az(zone, args.az_prefix):
                continue
            if args.az_map and zone not in mapped_ids:
                raise ValueError(f"Zenodo AZ is absent from --az-map: {zone}")
            yield pool, zone, utc(stamp), price, product


def zenodo(path, args, mapping):
    for pool, zone, stamp, price, product in zenodo_records(path, args, mapping):
        if not args.archive_start <= stamp < args.archive_end:
            raise ValueError(f"Zenodo record falls outside the declared file window: {stamp}")
        args.region_record_times.add(stamp)
        if product == "Linux/UNIX" and (not args.instance_type or pool in args.instance_type):
            yield pool, zone, stamp, price, None


def aws_history(path, args, mapping):
    payload = read_json(path)
    if payload.get("NextToken"):
        raise ValueError("AWS history export is paginated; export all pages")
    for row in payload["SpotPriceHistory"]:
        pool = row["InstanceType"]
        if row["ProductDescription"] != "Linux/UNIX":
            continue
        if args.instance_type and pool not in args.instance_type:
            continue
        zone = aws_zone(row.get("AvailabilityZone"), row.get("AvailabilityZoneId"),
                        mapping, args.az_prefix)
        yield pool, zone, utc(row["Timestamp"]), row["SpotPrice"], None


def skypilot(path, args, mapping):
    # The manifest supplies a time and a pinned local CSV path for each snapshot.
    for snapshot in read_json(path)["snapshots"]:
        stamp = utc(snapshot["observed_at"])
        with open_text(path.parent / Path(snapshot["file"])) as source:
            reader = csv.DictReader(source)
            required = {"Region", "InstanceType", "AvailabilityZone", "SpotPrice", "Price"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("missing columns in SkyPilot AWS vms.csv")
            for row in reader:
                pool = row["InstanceType"]
                column = "Price" if args.market == "on-demand" else "SpotPrice"
                if row["Region"] != args.region or not row[column].strip():
                    continue
                if args.instance_type and pool not in args.instance_type:
                    continue
                name = row["AvailabilityZone"]
                zone = args.region
                if args.market == "spot":
                    zone = aws_zone(name, name if name.startswith(args.az_prefix + "-")
                                    else None, mapping, args.az_prefix)
                yield pool, zone, stamp, row[column], None


def azure(path, args, _mapping):
    payload = read_json(path)
    if isinstance(payload, dict):
        if payload.get("NextPageLink"):
            raise ValueError("Azure export is paginated; combine all Items before ingestion")
        payload = payload["Items"]
    if not isinstance(payload, list):
        raise ValueError("expected an Azure Retail Items list")
    for row in payload:
        if row["armRegionName"] != args.region or row["type"] != "Consumption":
            continue
        if row["serviceName"] != "Virtual Machines" or row["unitOfMeasure"] != "1 Hour":
            continue
        if row.get("isPrimaryMeterRegion") is False:
            continue
        meter, sku, product = row["meterName"], row["skuName"], row["productName"]
        label = f"{meter} {sku} {product}".lower()
        if any(word in label for word in ("windows", "low priority", "promo")):
            continue
        if any(word in label for word in ("software", "red hat", "ubuntu pro", "suse")):
            continue
        if (" spot" in label) != (args.market == "spot"):
            continue
        pool = row["armSkuName"]
        if args.instance_type and pool not in args.instance_type:
            continue
        if utc(row["effectiveStartDate"]) > args.fetched:
            args.warnings["future_dated_azure_meters"] += 1
            continue
        if row["currencyCode"] != "USD" or row["tierMinimumUnits"] != 0:
            raise ValueError(f"unsupported Azure price currency or tier for {pool}")
        # The Retail API is a snapshot, not evidence of historical continuity.
        yield pool, args.region, args.fetched, row["retailPrice"], None


def gcp(path, args, _mapping):
    payload = read_json(path)
    if not payload["location"].rstrip("/").endswith("/regions/" + args.region):
        raise ValueError("GCP price history must be regional and match --region")
    pool = payload["machineType"]
    if args.instance_type and pool not in args.instance_type:
        return
    for row in payload["priceHistory"]:
        money = row["listPrice"]
        if money["currencyCode"] != "USD":
            raise ValueError("GCP listPrice currency is not USD")
        nanos = int(money.get("nanos", 0))
        units = int(money.get("units", 0))
        if units < 0 or not 0 <= nanos < 1_000_000_000:
            raise ValueError("invalid GCP listPrice")
        interval = row["interval"]
        start, end = utc(interval["startTime"]), utc(interval["endTime"])
        pacific = ZoneInfo("America/Los_Angeles")
        if any(stamp.astimezone(pacific).time() != time.min for stamp in (start, end)):
            raise ValueError("GCP price interval endpoints must be US-Pacific midnight")
        yield pool, args.region, start, units + nanos / 1_000_000_000, end


def aws_od(path, args, _mapping):
    """AWS EC2 public Linux On-Demand pricing page feed (od.json)."""
    payload = read_json(path)
    manifest = payload["manifest"]
    if manifest["currencyCode"] != "USD" or manifest["serviceId"] != "ec2":
        raise ValueError("expected the USD AWS EC2 On-Demand feed")
    if utc(manifest["hawkFilePublicationDate"]) > args.fetched:
        raise ValueError("AWS On-Demand feed was published after the declared fetch time")
    for row in payload["regions"][args.location].values():
        if row["Operating System"] != "Linux" or row["Pre Installed S/W"] != "NA":
            continue
        pool = row["Instance Type"]
        if not args.instance_type or pool in args.instance_type:
            yield pool, args.region, args.fetched, row["price"], None
