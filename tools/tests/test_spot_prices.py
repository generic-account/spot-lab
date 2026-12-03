import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.adapters.spot_prices import main, validate_rows


FIXTURES = Path(__file__).parent / "fixtures" / "prices"


def ingest(tmp_path, adapter, fixture, *extra, region="us-east-1", input_path=None):
    output = tmp_path / "prices.jsonl"
    bounds = (
        "--archive-start", "2026-11-01T00:00:00Z",
        "--archive-end", "2026-12-01T00:00:00Z",
    ) if adapter == "zenodo" else ()
    main([
        adapter, str(input_path or FIXTURES / fixture), str(output),
        "--region", region, "--source", "fixture", "--archive-version", "1",
        "--fetched", "2026-12-01T00:00:00Z", "--t0-utc", "2026-11-01T00:00:00Z",
        *bounds, *extra,
    ])
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    validate_rows(rows)
    meta = json.loads(output.with_suffix(".jsonl.meta.json").read_text())
    report = json.loads(output.with_suffix(".jsonl.coverage.json").read_text())
    assert meta["coverage"] == report["coverage"]
    return rows, meta


def test_archive_flat_observations_gaps_and_digest_stability(tmp_path):
    extra = ("--az-prefix", "use1", "--az-map", str(FIXTURES / "az-map.json"))
    rows, meta = ingest(tmp_path, "zenodo", "zenodo.tsv", *extra)
    assert meta["schema"] == "prices.spot.v1"
    assert meta["clock"] == "utc_hour"
    assert meta["az_map"] == {"us-east-1a": "use1-az4"}
    assert meta["source_sha256"] == hashlib.sha256((FIXTURES / "zenodo.tsv").read_bytes()).hexdigest()
    assert [(r["pool_type"], r["t_s"], r["usd_per_hour"]) for r in rows] == [
        ("g6e.xlarge", 0, 1), ("g6e.xlarge", 13 * 3600, 1.5), ("p5.48xlarge", 0, 24),
    ]
    gpu, flat = meta["coverage"]
    assert flat["observation_count"] == 3
    assert flat["intervals"] == [
        {"start_s": 0, "end_s": 64800, "end_inclusive": True},
        {"start_s": 259200, "end_s": 259200, "end_inclusive": True},
    ]
    assert flat["max_gap_s"] == 237600
    assert flat["gaps_over_12h"][0]["classification"] == "possible_archive_hole"
    assert meta["regional_cadence"]["possible_archive_holes"][0]["start_s"] == 64800
    assert gpu["gaps_over_12h"][0]["duration_s"] == 46800
    assert len(gpu["intervals"]) == 1

    first = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    new_input = relocated / "zenodo.tsv"
    shutil.copyfile(FIXTURES / "zenodo.tsv", new_input)
    ingest(relocated, "zenodo", "", *extra, input_path=new_input)
    assert first == {name: (relocated / name).read_bytes() for name in first}


@pytest.mark.skipif(not shutil.which("zstd"), reason="zstd unavailable")
def test_compressed_archive_hashes_original_bytes(tmp_path):
    archive = tmp_path / "archive.tsv.zst"
    with archive.open("wb") as output:
        subprocess.run(["zstd", "-qc", str(FIXTURES / "zenodo.tsv")], stdout=output, check=True)
    rows, meta = ingest(tmp_path, "zenodo", "", "--az-prefix", "use1", input_path=archive)
    assert len(rows) == 3
    assert meta["source_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()


def test_aws_query_with_flat_pool_and_predecessor(tmp_path):
    rows, meta = ingest(
        tmp_path, "aws-history", "aws-history.json",
        "--az-prefix", "use1", "--az-map", str(FIXTURES / "az-map.json"),
        "--history-start", "2026-11-01T00:00:00Z", "--history-end", "2026-11-03T00:00:00Z",
    )
    assert rows[1]["t_s"] == -3600
    assert meta["coverage"][1]["intervals"] == [
        {"start_s": 0, "end_s": 172800, "end_inclusive": True},
    ]
    assert meta["coverage"][0]["intervals"][0]["start_s"] == 86400
    assert meta["coverage"][1]["gaps_over_12h"] == []
    assert meta["coverage"][0]["no_predecessor"]["end_s"] == 86400
    assert meta["observation_semantics"] == "change_only"
    assert meta["join_rule"] == "carry_within_query_bounds"


def test_aws_history_requires_zone_mapping_for_names(tmp_path, capsys):
    with pytest.raises(SystemExit):
        ingest(tmp_path, "aws-history", "aws-history.json", "--az-prefix", "use1")
    assert "unknown or out-of-region AWS AZ" in capsys.readouterr().err


def test_gzip_on_demand_feed_filters_os(tmp_path):
    zipped = tmp_path / "od.json"
    zipped.write_bytes(gzip.compress((FIXTURES / "aws-od.json").read_bytes()))
    rows, meta = ingest(tmp_path, "aws-od", "", "--market", "on-demand",
                        "--location", "US East (N. Virginia)", input_path=zipped)
    assert [r["usd_per_hour"] for r in rows] == [55]
    assert rows[0]["zone"] == "us-east-1"
    assert meta["schema"] == "prices.on_demand.v1"


@pytest.mark.parametrize("market,price", [("spot", 28), ("on-demand", 91)])
def test_azure_is_snapshot_evidence(tmp_path, market, price):
    rows, meta = ingest(tmp_path, "azure-retail", "azure-retail.json",
                        "--market", market, region="eastus")
    assert rows[0]["usd_per_hour"] == price
    assert meta["coverage"][0]["span_s"] == 0


def test_gcp_preserves_intervals_across_dst_and_gaps(tmp_path):
    rows, meta = ingest(tmp_path, "gcp-history", "gcp-history.json", region="us-central1")
    assert meta["clock"] == "day_us_pacific"
    assert len(rows) == 1 and rows[0]["usd_per_hour"] == 52.7
    coverage = meta["coverage"][0]
    assert coverage["intervals"] == [
        {"start_s": 25200, "end_s": 201600, "end_inclusive": False},
        {"start_s": 288000, "end_s": 374400, "end_inclusive": False},
    ]
    assert coverage["max_gap_s"] == 86400


def test_skypilot_history_does_not_fill_between_snapshots(tmp_path):
    rows, meta = ingest(tmp_path, "skypilot", "skypilot.json", "--az-prefix", "use1")
    assert len(rows) == 1
    assert len(meta["coverage"][0]["intervals"]) == 2
    assert len(meta["snapshot_sha256"]) == 2
    assert meta["snapshot_sha256"][0] == {
        "file": "skypilot.csv", "observed_at": "2026-11-01T00:00:00+00:00",
        "sha256": hashlib.sha256((FIXTURES / "skypilot.csv").read_bytes()).hexdigest(),
    }
    assert meta["join_rule"] == "points_only"


@pytest.mark.parametrize("time,price", [(0, 2), (1, 1), (1, -1), (1, float("nan")), (1, "2")])
def test_validation_rejects_invalid_steps(time, price):
    with pytest.raises(ValueError):
        validate_rows([
            dict(pool_type="p5", zone="use1-az4", t_s=0, usd_per_hour=1),
            dict(pool_type="p5", zone="use1-az4", t_s=time, usd_per_hour=price),
        ])


def test_conflicting_pool_records_are_rejected(tmp_path, capsys):
    source = tmp_path / "conflicting.tsv"
    source.write_text(
        "use1-az4\tp5.48xlarge\tLinux/UNIX\t24\t2026-11-01T00:00:00Z\n"
        "use1-az4\tp5.48xlarge\tLinux/UNIX\t25\t2026-11-01T00:00:00Z\n"
    )
    with pytest.raises(SystemExit):
        ingest(tmp_path, "zenodo", "", "--az-prefix", "use1", input_path=source)
    assert "conflicting prices or intervals" in capsys.readouterr().err
    assert not (tmp_path / "prices.jsonl").exists()


def test_aws_history_rejects_incomplete_export(tmp_path, capsys):
    source = tmp_path / "paginated.json"
    source.write_text('{"SpotPriceHistory": [], "NextToken": "next"}')
    with pytest.raises(SystemExit):
        ingest(tmp_path, "aws-history", "", "--az-prefix", "use1", input_path=source)
    assert "export all pages" in capsys.readouterr().err

def test_azure_list_counts_future_rows_and_zero_prices(tmp_path):
    items = json.loads((FIXTURES / "azure-retail.json").read_text())["Items"]
    items[0]["retailPrice"] = 0
    items.append(dict(items[0], effectiveStartDate="2026-12-02T00:00:00Z", retailPrice=27))
    source = tmp_path / "azure-list.json"
    source.write_text(json.dumps(items))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    rows, meta = ingest(tmp_path, "azure-retail", "", "--expect-sha256", digest,
                        region="eastus", input_path=source)
    assert [row["usd_per_hour"] for row in rows] == [0]
    assert meta["warnings"] == {"future_dated_azure_meters": 1, "zero_prices": 1}
    assert meta["input_files"] == [source.name]
    assert len(meta["recipe_code_sha256"]) == 64


def test_stored_azure_export(tmp_path):
    relative = Path("data/raw/azureprice/retail_gpu_2026-12-03.json")
    candidates = [Path(__file__).resolve().parents[2] / relative,
                  Path.home() / "workspace/spot-lab" / relative]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None:
        pytest.skip("stored Azure Retail export unavailable")
    for market in ("spot", "on-demand"):
        rows, meta = ingest(tmp_path, "azure-retail", "", "--market", market,
                            "--fetched", "2026-12-03T23:59:59Z",
                            region="eastus", input_path=source)
        assert rows
        assert meta["join_rule"] == "points_only"


def test_zenodo_region_cadence_uses_unselected_pools(tmp_path):
    source = tmp_path / "region.tsv"
    source.write_text(
        "use1-az4\tp5\tLinux/UNIX\t24\t2026-11-01T06:00:00Z\n"
        "use1-az4\tother\tLinux/UNIX\t1\t2026-11-02T00:00:00Z\n"
        "use1-az4\tp5\tLinux/UNIX\t24\t2026-11-02T18:00:00Z\n"
        "use1-bos1-az1\tp5\tLinux/UNIX\t80\t2026-11-03T00:00:00Z\n"
    )
    rows, meta = ingest(tmp_path, "zenodo", "", "--az-prefix", "use1", "--az-map",
                        str(FIXTURES / "az-map.json"), "--instance-type", "p5", input_path=source)
    assert len(rows) == 1
    coverage = meta["coverage"][0]
    assert coverage["no_predecessor"]["end_s"] == 21600
    assert coverage["gaps_over_12h"][0]["classification"] == "stable_price"
    assert coverage["intervals"] == [
        {"start_s": 21600, "end_s": 151200, "end_inclusive": True},
    ]


def test_zenodo_rejects_unmapped_regional_zone(tmp_path, capsys):
    source = tmp_path / "unmapped.tsv"
    source.write_text("use1-az9\tp5\tLinux/UNIX\t24\t2026-11-01T00:00:00Z\n")
    with pytest.raises(SystemExit):
        ingest(tmp_path, "zenodo", "", "--az-prefix", "use1", "--az-map",
               str(FIXTURES / "az-map.json"), input_path=source)
    assert "absent from --az-map" in capsys.readouterr().err


def test_invalid_azure_payload_reports_cli_error(tmp_path, capsys):
    source = tmp_path / "invalid.json"
    source.write_text('{"Items": 42}')
    with pytest.raises(SystemExit):
        ingest(tmp_path, "azure-retail", "", region="eastus", input_path=source)
    assert "expected an Azure Retail Items list" in capsys.readouterr().err


def test_sha256_mismatch_preserves_output(tmp_path, capsys):
    output = tmp_path / "prices.jsonl"
    output.write_text("old version")
    with pytest.raises(SystemExit):
        ingest(tmp_path, "azure-retail", "azure-retail.json", "--expect-sha256",
               "0" * 64, region="eastus")
    assert "input SHA-256 mismatch" in capsys.readouterr().err
    assert output.read_text() == "old version"


def test_gcp_rejects_non_midnight_interval(tmp_path, capsys):
    source = tmp_path / "bad-interval.json"
    source.write_text((FIXTURES / "gcp-history.json").read_text().replace("T07:00:00", "T08:00:00"))
    with pytest.raises(SystemExit):
        ingest(tmp_path, "gcp-history", "", region="us-central1", input_path=source)
    assert "must be US-Pacific midnight" in capsys.readouterr().err
