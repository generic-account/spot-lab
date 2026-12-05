#!/usr/bin/env python3
"""Capture or compare the pre-PP CLI artifacts (docs/design/pp.md §6.7).

From the repo root after building bin/spotlab-run:
  python3 tools/goldens/pp1_reference.py capture /tmp/pp1_reference.json
  python3 tools/goldens/pp1_reference.py check tools/goldens/pp1_reference.json

The existing golden_reproduces test separately checks the engine ordering trace.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path("spotlab/tests/golden")
LEVELS = ("minimal", "standard", "full")
# The first three paths are already represented in the 14 goldens. The checked-in
# failure-free run config also covers the run.v2 CLI path used by sizing probes.
COVERAGE = {
    "notice_drain": "drain_notice",
    "standby_promotion": "overprovision_fallback",
    "availability_windows": "avail_windows",
    "failure_free_run_config": "failure_free",
    "nic_burst_to_baseline": "nic_burst",
}


def read_json(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def run_case(binary, fixture, level, out):
    subprocess.run([binary, "--outputs", level, fixture, out], cwd=ROOT, check=True)
    manifest = read_json(out / "manifest.json")
    outputs = read_json(out / "outputs.json")
    source = manifest["commits"]["spotlab"]
    ids = {key: manifest[key] for key in ("candidate_id", "run_id")}
    # Same manifest exclusions as spotlab/tests/golden.rs. The outputs index
    # carries the same producing commit in its spotlab field.
    for key in ("commits", "il_patches", "relocated"):
        manifest.pop(key, None)
    del outputs["spotlab"]
    artifacts = {
        "manifest.json": canonical_digest(manifest),
        "outputs.json": canonical_digest(outputs),
    }
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name not in (*artifacts, "timing.json"):
            artifacts[path.name] = digest(path.read_bytes())
    required = {"run.toml", "instances.jsonl", *outputs["files"]}
    if not required <= artifacts.keys() or outputs["level"] != level:
        raise ValueError(f"{fixture} at {level} has missing or mislabeled artifacts")
    if artifacts["run.toml"] != digest((ROOT / fixture).read_bytes()):
        raise ValueError(f"{fixture} differs from the emitted run.toml")
    return source, {**ids, "sha256": artifacts}


def nic_burst_fixture(path):
    # Reuse the notice replacement and its trace. Boot takes 10 seconds and
    # the replacement NIC falls to its baseline two seconds into weight load.
    text = (ROOT / GOLDEN / "fixtures/drain_notice.toml").read_text()
    text = (
        text.replace('experiment = "golden"', 'experiment = "pp1-reference-nic-burst"')
        .replace('hardware = "h100"', 'hardware = "auto"')
        .replace("kv_blocks = 20000", "kv_blocks = 2048")
        .replace("p5.48xlarge", "g6e.2xlarge")
        .replace("tp = 4", "tp = 1")
        .replace("replicas = 4", "replicas = 2")
    )
    path.write_text(text + "\n[network]\nburst_s = 12\n")


def collect(binary):
    fixtures = {
        name: GOLDEN / "fixtures" / f"{name}.toml"
        for name in read_json(ROOT / GOLDEN / "GOLDEN.json")["fixtures"]
    }
    fixtures["failure_free"] = Path("tools/tests/fixtures/no_availability_run.toml")
    cases = {}
    sources = set()
    with tempfile.TemporaryDirectory(prefix="spotlab-pp1-") as scratch:
        scratch = Path(scratch)
        nic_burst_fixture(scratch / "nic_burst.toml")
        fixtures["nic_burst"] = scratch / "nic_burst.toml"
        for name, fixture in fixtures.items():
            levels = {}
            for level in LEVELS:
                source, result = run_case(binary, fixture, level, scratch / name / level)
                sources.add(source)
                levels[level] = result
            origin = "derived from drain_notice" if name == "nic_burst" else fixture.as_posix()
            cases[name] = {"fixture": origin, "levels": levels}
    (source,) = sources
    return {"schema": "pp1-reference.v1", "source": source, "coverage": COVERAGE, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "check"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--bin", type=Path, default=ROOT / "bin/spotlab-run")
    args = parser.parse_args()
    actual = collect(args.bin.resolve())
    if args.action == "capture":
        args.manifest.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        return

    expected = read_json(args.manifest)
    for key in ("schema", "coverage"):
        if actual[key] != expected[key]:
            raise SystemExit(f"Reference {key} differs")
    differences = []
    for name in sorted(actual["cases"].keys() | expected["cases"].keys()):
        case = actual["cases"].get(name)
        reference = expected["cases"].get(name)
        if case is None or reference is None or case["fixture"] != reference["fixture"]:
            differences.append(name)
            continue
        for level in LEVELS:
            current = case["levels"][level]
            before = reference["levels"].get(level, {})
            for key in ("candidate_id", "run_id"):
                if current[key] != before.get(key):
                    differences.append(f"{name}/{level}/{key}")
            hashes = before.get("sha256", {})
            for artifact in sorted(current["sha256"].keys() | hashes.keys()):
                if current["sha256"].get(artifact) != hashes.get(artifact):
                    differences.append(f"{name}/{level}/{artifact}")
    if differences:
        raise SystemExit("Reference differs:\n  " + "\n  ".join(differences))
    print(f"Matched {len(actual['cases'])} fixtures at {len(LEVELS)} output levels")


if __name__ == "__main__":
    main()
