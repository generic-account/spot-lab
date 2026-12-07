#!/usr/bin/env python3
"""Capture or compare the pre-PP planner, sizing and CLI artifacts (§6.7).

From the repo root with the planner dependencies and a freshly built spotlab-run:
  python3 tools/goldens/pp1_reference.py capture /tmp/pp1_reference.json
  python3 tools/goldens/pp1_reference.py check tools/goldens/pp1_reference.json

For capture, run this script from the base checkout, using its binary and planner.
The existing golden_reproduces test separately checks the engine ordering trace.
"""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib


ROOT = Path.cwd()
BASE_COMMIT = "b6f6362ac556aa58a143d6e9d44b766bca5e2bc2"
SCHEMA = "pp1-reference.v2"
GOLDEN = Path("spotlab/tests/golden")
GOLDEN_NAMES = {
    "avail_windows", "dp_attention", "drain", "drain_notice", "event_conditioned",
    "jit_hybrid", "kv_preemption", "migrate_all_stop_and_copy", "migrate_all_two_phase",
    "overprovision_fallback", "pd", "replay", "sessions", "spec_decode",
}
REQUIRED_CASES = GOLDEN_NAMES | {"failure_free", "nic_burst"}
PLANNER_CASES = {"aggregated", "pd", "availability", "sizing"}
LEVELS = ("minimal", "standard", "full")
COVERAGE = {
    "notice_drain": "drain_notice",
    "standby_promotion": "overprovision_fallback",
    "availability_windows": "avail_windows",
    "failure_free_run_config": "failure_free",
    "nic_burst_to_baseline": "nic_burst",
    "planner_sizing_probe": "sizing",
}


# Artifacts moved on purpose since the reference was captured, each with its reason. `check`
# lists them as explained instead of failing on them; a recapture drops the entry. Every other
# artifact must still match byte for byte. (The convergence moves are not listed: they are
# attributed in convergence.md "As built", PP1 reference recheck, and await a recapture on main
# once its two open findings are decided.)
EXPECTED_MOVES = [
    {
        "change": "drained-run series (branch fin-obs; arch.md 6.2, schemas 6.7.3)",
        "reason": "These fixtures drain before t_end (or, for sessions, kept the clock running only "
                  "for no-op T_abandon checks of resolved requests, to 647.9 s). The k*dt grid now "
                  "stops at the last event, so the frozen rest is one row cut at t_warm / t_end / "
                  "sim_end: ts_* rows merge (sums and time integrals unchanged) and outputs.json row "
                  "counts and sizes follow. summary, requests, instances and events are unchanged.",
        "artifacts": {
            "avail_windows/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "avail_windows/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "drain/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "drain/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "drain_notice/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "drain_notice/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "event_conditioned/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "event_conditioned/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "jit_hybrid/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "jit_hybrid/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "migrate_all_stop_and_copy/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "migrate_all_stop_and_copy/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "migrate_all_two_phase/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "migrate_all_two_phase/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "overprovision_fallback/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "overprovision_fallback/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "pd/full": ("outputs.json", "ts_fleet.parquet", "ts_role.parquet"),
            "replay/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "replay/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "sessions/minimal": ("outputs.json", "ts_fleet.parquet", "ts_role.parquet"),
            "sessions/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "sessions/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "spec_decode/standard": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
            "spec_decode/full": ("outputs.json", "ts_fleet.parquet", "ts_replica.parquet", "ts_role.parquet"),
        },
    },
]


def explained(difference):
    """The reason for an expected move of `difference` ("case/level/artifact"), or None."""
    case_level, _, artifact = difference.rpartition("/")
    for move in EXPECTED_MOVES:
        if artifact in move["artifacts"].get(case_level, ()):
            return move["change"]
    return None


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


@contextmanager
def planner_inputs():
    # run.v2 hashes absolute paths, including paths incorporated into pairing IDs.
    # Use the same actual paths on every host so we can compare original bytes and IDs.
    root = Path("/tmp/spotlab-pp1-reference-inputs")
    with root.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root.mkdir()
        try:
            for path in ("catalog", "configs", "experiments", "providers", "spotlab/configs",
                         "spotlab/tests/fixtures", "spotlab/tests/golden/fixtures",
                         "spotlab-core/tests/fixtures", "tools/tests/fixtures"):
                shutil.copytree(ROOT / path, root / path)
            yield root
        finally:
            shutil.rmtree(root)


def planned_run_identities(binary, root, files):
    from tools.planner.ids import identity_batch

    texts = [file.read_bytes() for file in files]
    configs = [tomllib.loads(data.decode()) for data in texts]
    return [
        {"candidate_id": ids["candidate_id"], "run_id": ids["run_id"], "toml_sha256": digest(data)}
        for ids, data in zip(identity_batch(configs, binary, root), texts, strict=True)
    ]


def collect_plans(binary, scratch):
    import pyarrow.parquet as pq

    from tools.planner import plan, runner, sizing
    from tools.tests.test_planner import _pd_spec
    from tools.tests.test_search_v3 import spec as sizing_spec

    plans = {}
    with planner_inputs() as root:
        specs = {
            "aggregated": root / "experiments/examples/ff_tiny.toml",
            "pd": _pd_spec(scratch, tp=2),
            "availability": root / "tools/tests/fixtures/avail_spec_v4.toml",
        }
        for name, spec in specs.items():
            out = scratch / name
            plan.plan(spec, plan.Options(root, root, out, coverage=[], spotlab_bin=binary))
            candidates = pq.read_table(out / "candidates.parquet", columns=["candidate_key"])
            lines = [json.loads(line) for line in (out / "plan.jsonl").read_text().splitlines()]
            files = [out / line["toml"] for line in lines]
            runs = planned_run_identities(binary, root, files)
            for line, run in zip(lines, runs, strict=True):
                for field, planner_id in (("run_id", line["planner_key"]),
                                          ("candidate_id", line["meta"]["candidate_key"])):
                    if run[field] != planner_id:
                        raise ValueError(f"{name}/{line['toml']}: planner {field} differs from Rust")
                run["toml"] = line["toml"]
            plans[name] = {"candidate_ids": candidates.column("candidate_key").to_pylist(), "runs": runs}

        spec = sizing_spec(scratch, tp="tp = [4]", max_n=1, modes='["failure_free"]')
        # Use checked-in inputs and a trace the single-instance probe can serve.
        spec.write_text(
            spec.read_text()
            .replace("data/env/fit_pooled.json", "spotlab-core/tests/fixtures/env/fit_us-east-2a.json")
            .replace("experiments/examples/data/mooncake-conversation-slice120.c131072.jsonl",
                     "spotlab/tests/golden/fixtures/w.jsonl")
        )
        out = scratch / "sizing"
        executions = scratch / "sizing-executions"
        opts = plan.Options(root, root, out, coverage=[], spotlab_bin=binary)
        run_probes = sizing.runner_run_fn(
            out, executions, binary, workers=1, outputs="minimal",
            root=root, data_root=root,
        )
        result = sizing.size(spec, opts, run_probes)
        probes = [probe for unit in result["units"].values() for probe in unit["probes"]]
        files = [out / "sizing_runs" / f"{probe['planner_key']}.toml" for probe in probes]
        runs = planned_run_identities(binary, root, files)
        index = runner.read_index(executions)
        for probe, run in zip(probes, runs, strict=True):
            key = probe["planner_key"]
            entry = index[key]
            if probe["status"] != "ok":
                raise ValueError(f"sizing probe {key} had status {probe['status']}: {entry['reason']}")
            manifest = read_json(executions / entry["dir"] / "manifest.json")
            if (key != probe["run_id"] or key != run["run_id"] or key != manifest["run_id"]
                    or run["candidate_id"] != entry["meta"]["candidate_key"]
                    or run["candidate_id"] != manifest["candidate_id"]):
                raise ValueError(f"sizing probe {key} changed identity")
            run["toml"] = f"sizing_runs/{key}.toml"
        plans["sizing"] = {"runs": runs}
    return plans


def require_inventory(label, actual, required):
    missing = sorted(required - set(actual))
    extra = sorted(set(actual) - required)
    if missing or extra:
        raise ValueError(f"{label} inventory differs (missing {missing}, extra {extra})")


def validate_inventory(reference):
    if reference["schema"] != SCHEMA:
        raise ValueError(f"Expected reference schema {SCHEMA}")
    cases = reference["cases"]
    planner = reference["planner"]
    require_inventory("CLI fixture", cases, REQUIRED_CASES)
    require_inventory("planner fixture", planner, PLANNER_CASES)
    if reference["coverage"] != COVERAGE:
        raise ValueError("Reference coverage targets differ")
    for target in COVERAGE.values():
        if target not in cases and target not in planner:
            raise ValueError(f"Missing coverage target {target}")
    for name, case in cases.items():
        require_inventory(f"{name} output level", case["levels"], set(LEVELS))
    for name, plan in planner.items():
        if not plan["runs"] or (name != "sizing" and not plan["candidate_ids"]):
            raise ValueError(f"Empty {name} planner fixture")


def collect(binary):
    goldens = read_json(ROOT / GOLDEN / "GOLDEN.json")["fixtures"]
    require_inventory("checked-in golden", goldens, GOLDEN_NAMES)
    fixtures = {
        name: GOLDEN / "fixtures" / f"{name}.toml"
        for name in goldens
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
        planner = collect_plans(binary, scratch)
    (source,) = sources
    reference = {"schema": SCHEMA, "source": source, "coverage": COVERAGE.copy(), "cases": cases,
                 "planner": planner, "planner_binary_source": source}
    validate_inventory(reference)
    return reference


def compare(actual, expected):
    validate_inventory(actual)
    validate_inventory(expected)
    if expected["source"] != BASE_COMMIT:
        raise ValueError(f"Expected a reference captured at {BASE_COMMIT}")
    differences = []
    for name in sorted(REQUIRED_CASES):
        case = actual["cases"][name]
        reference = expected["cases"][name]
        if case["fixture"] != reference["fixture"]:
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
    for name in sorted(PLANNER_CASES):
        plan, reference = actual["planner"][name], expected["planner"][name]
        if plan.get("candidate_ids") != reference.get("candidate_ids"):
            differences.append(f"planner/{name}/candidate_ids")
        if [run["toml"] for run in plan["runs"]] != [run["toml"] for run in reference["runs"]]:
            differences.append(f"planner/{name}/run inventory or order")
        runs = {run["toml"]: run for run in plan["runs"]}
        before = {run["toml"]: run for run in reference["runs"]}
        for toml in sorted(runs.keys() & before.keys()):
            for key in ("candidate_id", "run_id", "toml_sha256"):
                if runs[toml][key] != before[toml][key]:
                    differences.append(f"planner/{name}/{toml}/{key}")
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "check"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--bin", type=Path, default=ROOT / "bin/spotlab-run")
    args = parser.parse_args()
    # This script can sit outside the base checkout; imports must use that checkout.
    sys.path.insert(0, str(ROOT))
    if args.action == "capture":
        actual = collect(args.bin.resolve())
        if actual["source"] != BASE_COMMIT:
            raise SystemExit(f"Capture requires a binary built from {BASE_COMMIT}")
        args.manifest.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        return

    expected = read_json(args.manifest)
    validate_inventory(expected)
    actual = collect(args.bin.resolve())
    differences = compare(actual, expected)
    moves = [(d, explained(d)) for d in differences]
    for d, why in moves:
        if why:
            print(f"moved as expected ({why}): {d}")
    differences = [d for d, why in moves if not why]
    if differences:
        raise SystemExit("Reference differs:\n  " + "\n  ".join(differences))
    count = sum(len(plan["runs"]) for plan in actual["planner"].values())
    print(f"Matched {len(actual['cases'])} fixtures at {len(LEVELS)} output levels, "
          f"and {count} generated TOMLs with candidate/run IDs across {len(PLANNER_CASES)} planner fixtures")


if __name__ == "__main__":
    main()
