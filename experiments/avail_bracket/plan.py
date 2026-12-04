"""Assemble the Stage 1 runner plans from static experiment.v3 axes."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

import tomli_w

from analysis.avail_grid import describe_from_config
from tools.paths import data_root
from tools.planner.ids import rep_seed

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "avail_bracket_f1f2.toml"
SYSTEMS = "vendor/aisim_data_cache/systems/local-1532e7b8a25266a9-7874681bc00f"
SHAPES = {"p5.48xlarge": (8, 4), "g7e.24xlarge": (4, 17)}
BLOCKS = ("0", "1", "1-H", "1-S", "1-Br", "ff", "1-ext")
EXPECTED = {
    "0": {"V0": 4, "V1": 4, "V2": 4},
    "1": dict.fromkeys(("V0", "V0.5", "V1", "V2"), 108),
    "1-H": dict.fromkeys(("V0", "V1"), 216),
    "1-S": dict.fromkeys(("V1-od", "V1-cd900", "V1-nofb"), 54),
    "1-Br": {"V0-kill": 54},
    "ff": {"ff": 54},
    "1-ext": {"V0": 48, "V0.5": 48, "V1": 48, "V2": 48, "ff": 8},
}


def overlay(base, changes):
    out = deepcopy(base)
    for key, value in sorted(changes.items()):
        out[key] = overlay(out.get(key, {}), value) if isinstance(value, dict) else value
    return out


def fleet_class(candidate):
    role = candidate["aggregated"]
    tp, count = SHAPES[role["instance_type"]]
    if role["tp"] != tp:
        return None
    if role["replicas"] == count - 1 and role["spot_fraction"] == 0.0:
        return "on_demand" if candidate["policy"] == "drain" else None
    if role["replicas"] != count:
        return None
    if role["standby"] != int(candidate["policy"] == "overprovision_fallback"):
        return None
    return {1.0: "full_spot", 1 / count: "on_demand_base",
            ((count + 1) // 2) / count: "spot_fraction_0.5"}.get(role["spot_fraction"])


def include(block, line, fleet):
    if fleet is None:
        return False
    rep = line["rep"]
    if block == "0":
        return fleet == "full_spot"
    if block == "ff":
        return fleet == "on_demand" or rep < 3
    if block == "1-ext":
        return rep >= 9 and (line["mode"] != "failure_free" or fleet == "on_demand")
    return fleet != "on_demand"


def plan_block(block, dest, data):
    core = tomllib.loads(CORE.read_text())
    changes = {} if block == "1" else tomllib.loads((HERE / f"{block}.toml").read_text())
    variants = changes.pop("variants", {"base": {}})
    spec = overlay(core, changes)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "runs").mkdir(exist_ok=True)
    lines, classes, counts = [], {}, Counter()
    summaries = []
    with TemporaryDirectory() as scratch:
        for variant, settings in sorted(variants.items()):
            source = Path(scratch) / variant
            source.mkdir()
            spec_path = source / "spec.toml"
            spec_path.write_text(tomli_w.dumps(overlay(spec, settings)))
            subprocess.run(
                [sys.executable, "-m", "tools.planner", "plan", str(spec_path), "--out", str(source),
                 "--data-root", str(data), "--timing-dir", str(data / "data/timing/specs"),
                 "--systems", str(data / "data" / SYSTEMS), "--no-refstats"], check=True,
            )
            summary = json.loads((source / "plan.json").read_text())
            summaries.append(summary)
            for raw in (source / "plan.jsonl").read_text().splitlines():
                line = json.loads(raw)
                path = source / line["toml"]
                cfg = tomllib.loads(path.read_text())
                fleet = fleet_class(cfg["candidate"])
                if not include(block, line, fleet):
                    continue
                if line["status"] != "planned" or line["meta"].get("ff_siblings"):
                    raise ValueError(f"{block}: expected a directly runnable arm: {raw}")
                if block == "ff" and line["meta"].get("ff_rebill_eligible") is not False:
                    raise ValueError(f"{block}: P3c did not mark {line['planner_key']} for a direct run")
                classes[line["meta"]["candidate_key"]] = fleet
                counts[describe_from_config(cfg, line["meta"])["variant"]] += 1
                shutil.copyfile(path, dest / line["toml"])
                lines.append(line)
    if counts != EXPECTED[block]:
        raise ValueError(f"{block}: planned {dict(counts)}, expected {EXPECTED[block]}")
    summary["cells"] = sorted(
        {cell["key"]: cell for doc in summaries for cell in doc["cells"]}.values(),
        key=lambda cell: cell["key"],
    )
    write_plan(dest, summary, lines, classes)
    print(f"{block}: {len(lines)} runs, {len(lines) * 0.05:.2f} CPU-h, {dict(sorted(counts.items()))}")


def write_plan(dest, summary, lines, classes):
    summary["n_candidates"] = len(classes)
    summary["n_feasible"] = len(classes)
    summary["n_after_reduction"] = len(classes)
    summary["n_runs"] = len(lines)
    summary["n_runs_by_mode"] = dict(Counter(line["mode"] for line in lines))
    summary["n_unsupported"] = 0
    # The scratch TOML is a Cartesian product, so it must never be used to replan.
    summary.pop("spec", None)
    summary["options"]["out"] = str(dest.resolve())
    (dest / "plan.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (dest / "fleet-class.json").write_text(json.dumps(classes, indent=2, sort_keys=True) + "\n")
    keys = [line["planner_key"] for line in lines]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{dest}: duplicate planner keys")
    (dest / "plan.jsonl").write_text("".join(json.dumps(line, sort_keys=True) + "\n"
                                           for line in sorted(lines, key=lambda line: line["planner_key"])))


def combine(root, blocks, name):
    dest = root / name
    (dest / "runs").mkdir(parents=True, exist_ok=True)
    lines, classes, cells = [], {}, {}
    for block in blocks:
        source = root / block
        summary = json.loads((source / "plan.json").read_text())
        cells.update({cell["key"]: cell for cell in summary["cells"]})
        classes.update(json.loads((source / "fleet-class.json").read_text()))
        for raw in (source / "plan.jsonl").read_text().splitlines():
            line = json.loads(raw)
            shutil.copyfile(source / line["toml"], dest / line["toml"])
            lines.append(line)
    summary["cells"] = [cells[key] for key in sorted(cells)]
    write_plan(dest, summary, lines, classes)


def verify_pairing(root):
    process_by_h_rep = {}
    universe = None
    arms = {}
    ff_cells = set()
    for block in BLOCKS:
        source = root / block
        for raw in (source / "plan.jsonl").read_text().splitlines():
            line = json.loads(raw)
            cfg = tomllib.loads((source / line["toml"]).read_text())
            meta, rep = line["meta"], line["rep"]
            if (cfg["rep"], cfg["seed_base"], int(meta["rep_seed"])) != (rep, 20261201, rep_seed(20261201, rep)):
                raise ValueError(f"{block}: wrong CRN seed for {line['planner_key']}")
            if cfg["pool_universe"] != (universe or cfg["pool_universe"]):
                raise ValueError(f"{block}: inconsistent pool universe")
            universe = cfg["pool_universe"]
            if cfg["mode"] == "failure_free":
                ff_cells.add(meta["cell"])
                continue
            ff_cells.add(meta["ff_cell"])
            arm = describe_from_config(cfg, meta)["variant"]
            env = {k: v for k, v in cfg["environment"].items()
                   if k not in ("availability", "availability_window_start", "unavailable", "launch")}
            key = (env["h_per_instance_day"], rep)
            process = (env, cfg["seed_base"], cfg["windows"], cfg["zone"])
            if process_by_h_rep.setdefault(key, process) != process:
                raise ValueError(f"{block}: inconsistent event stream inputs at {key}")
            arms.setdefault((block, arm, *key), set()).add(meta["candidate_key"])
    for (block, arm, h, rep), candidates in sorted(arms.items()):
        reference = {"0": "V0", "1": "V0", "1-H": "V0", "1-ext": "V0"}.get(block)
        if reference and candidates != arms[block, reference, h, rep]:
            raise ValueError(f"{block}: unpaired candidate grid for {arm}, h={h}, rep={rep}")
    if len(ff_cells) != 1:
        raise ValueError(f"expected one shared failure-free cell, found {sorted(ff_cells)}")
    print(f"Verified common pool universe and stream inputs for {len(process_by_h_rep)} (hazard, rep) groups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=(*BLOCKS, "all", "with-extension"))
    parser.add_argument("--out", type=Path, default=Path("burst_plans/avail-bracket"))
    args = parser.parse_args()
    if args.block == "with-extension":
        combine(args.out, ("stage1", "1-ext"), "with-extension")
        return
    for block in BLOCKS if args.block == "all" else (args.block,):
        plan_block(block, args.out / block, data_root())
    if args.block == "all":
        verify_pairing(args.out)
        combine(args.out, BLOCKS[1:-1], "stage1")


if __name__ == "__main__":
    main()
