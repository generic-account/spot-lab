"""Shared run.v3 identity and planner contract vectors."""

import copy
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import tomli_w

from tools.planner import runner
from tools.planner.ids import canonical_json, content_id, id_of, snapshot_inputs

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "spotlab/tests/fixtures/ids_v3.json").read_text())
IDS = ("run_id", "env_id", "candidate_id")
VECTORS = [v for group in FIXTURE["id0_vectors"].values() for v in group]
PLANNER = {v["id"]: v for v in FIXTURE["planner_vectors"]}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode() if isinstance(data, str) else data)


def materialize(root, base="pd", ops=()):
    inputs = FIXTURE["inputs"]
    for path, kind in inputs["repo"].items():
        write(root / path, (ROOT / path).read_bytes())
        if kind == "file+sidecar":
            sidecar = path.removesuffix(".jsonl") + ".meta.json"
            write(root / sidecar, (ROOT / sidecar).read_bytes())
    for path, data in inputs["synthetic"].items():
        write(root / path, data)
    variant = FIXTURE["variants"].get(base, {})
    cfg = tomllib.loads(FIXTURE["bases"][variant.get("base", base)]["v3_toml"])
    prefix = ""
    reformat = False
    for op in [*variant.get("ops", []), *ops]:
        name = op["op"]
        if "path" in op:
            node = cfg
            *ancestors, key = op["path"]
            for selector in ancestors:
                node = node[selector] if isinstance(selector, int) else node.setdefault(selector, {})
            if name == "delete":
                del node[key]
            elif name == "set":
                node[key] = copy.deepcopy(op["value"])
            elif name == "set_toml_literal":
                node[key] = tomllib.loads("value = " + op["literal"])["value"]
            elif name == "set_input_ref":
                node[key] = {"input_ref": op["input"]}
            elif name == "set_input_ref_sha256":
                node[key] = dict(node[key], sha256=op["sha256"])
            else:
                raise AssertionError(name)
        elif name == "replace_input_text":
            path = root / op["input"]
            text = path.read_bytes().decode()
            assert text.count(op["old"]) == 1, path
            write(path, text.replace(op["old"], op["new"]))
        elif name == "add_input_file":
            write(root / op["input"], op["content"])
        elif name == "add_input_symlink":
            (root / op["input"]).symlink_to(op["target"])
        elif name == "relocate_all_inputs":
            prefix = op["prefix"]
            children = list(root.iterdir())
            (root / prefix).mkdir()
            for child in children:
                child.rename(root / prefix / child.name)
        elif name == "reformat":
            reformat = True
        else:
            raise AssertionError(name)

    def refs(node):
        if isinstance(node, list):
            return [refs(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "input_ref" in node or node.get("sha256") == "{{content_id}}":
            path = node.get("input_ref", node.get("path"))
            kind = inputs["repo"].get(path, "dir" if path.endswith("/systems") else "file")
            try:
                digest = content_id(root / (prefix + path), kind)
            except ValueError as exc:
                assert "input_not_regular" in str(exc)
                digest = "0" * 64
            return {"path": prefix + path, "sha256": digest}
        return {key: refs(value) for key, value in node.items()}

    cfg = refs(cfg)
    if reformat:
        cfg = dict(reversed(list(cfg.items())))
    text = tomli_w.dumps(cfg)
    if reformat:
        text = "\n".join("# reordered\n" + line if line.startswith("[") else line
                         for line in text.splitlines()) + "\n"
    return cfg, text


@pytest.fixture(scope="module")
def binary():
    path = Path(os.environ.get("SPOTLAB_RUN", ROOT / "bin/spotlab-run")).resolve()
    if not path.is_file():
        pytest.skip("spotlab-run has not been built")
    return path


def single(binary, text, root):
    write(root / "run.toml", text)
    proc = subprocess.run([binary, "identity", "run.toml"], cwd=root, text=True, capture_output=True)
    if proc.returncode:
        return {"error": proc.stderr.removeprefix("error: ").strip()}
    result = json.loads(proc.stdout)
    assert id_of(result["r"]) == result["run_id"]
    return result


@pytest.mark.parametrize("vector", FIXTURE["framing_vectors"], ids=lambda v: v["id"])
def test_framing_vectors(tmp_path, vector):
    path = tmp_path / "input.jsonl"
    if vector["kind"] == "dir":
        for name, value in vector["files"].items():
            write(path / name, value)
        for name in vector.get("empty_dirs", []):
            (path / name).mkdir(parents=True)
    else:
        write(path, vector["file"])
        if "sidecar" in vector:
            write(path.with_suffix(".meta.json"), vector["sidecar"])
    assert content_id(path, vector["kind"]) == vector["sha256"]


@pytest.mark.parametrize("vector", FIXTURE["canonical_vectors"], ids=lambda v: v["description"])
def test_canonical_vectors(vector):
    assert canonical_json(vector["r_fragment"]) == vector["canonical"]
    assert id_of(vector["r_fragment"]) == vector["id_of"]


def test_id0_vectors_and_batch(binary, tmp_path):
    requests = []
    results = {}

    def evaluate(name, base, ops=()):
        root = tmp_path / name
        cfg, text = materialize(root, base, ops)
        result = single(binary, text, root)
        requests.append({"text": text, "base": str(root)})
        results[name] = result
        return cfg, result

    for base in [*FIXTURE["bases"], *FIXTURE["variants"]]:
        _, result = evaluate(base, base)
        assert "error" not in result, result
        base_record = FIXTURE["bases"].get(base) or FIXTURE["variants"][base]
        assert {key: result[key] for key in IDS} == base_record["expected_ids"], result["r"]
    for vector in VECTORS:
        name = vector["id"]
        cfg, result = evaluate(name, vector["base"], vector["ops"])
        if "expect_error" in vector:
            assert vector["expect_error"] in result.get("error", ""), (name, result)
            if field := vector.get("expect_input_error"):
                expected = results[vector["base"]]["inputs"].copy()
                systems = expected.pop("engine.systems")
                expected.update({"engine.decode.systems": systems, field: systems})
                with pytest.raises(ValueError, match=rf"plan_stale: {field} .*input_not_regular"):
                    snapshot_inputs(cfg, tmp_path / name, {}, expected=expected)
            continue
        assert "error" not in result, (name, result)
        if "compare_ops" in vector:
            _, other = evaluate(f"{name}-comparison", vector["base"], vector["compare_ops"])
            assert "error" not in other, other
        else:
            other = results[vector.get("compare_to", vector["base"])]
        for key, relation in vector["expect"].items():
            assert (result[key] == other[key]) == (relation == "same"), (vector["id"], key)
        if "compare_ops" not in vector:
            assert {key: result[key] for key in IDS} == vector["expected_ids"], name
    assert PLANNER["identity_batch_equals_single"]
    out = subprocess.run([binary, "identity", "--batch"], text=True, check=True, capture_output=True,
                         input="".join(json.dumps(r) + "\n" for r in requests))
    assert [json.loads(line) for line in out.stdout.splitlines()] == list(results.values())


def test_batch_path_and_malformed_line(binary, tmp_path):
    _, text = materialize(tmp_path)
    expected = single(binary, text, tmp_path)
    assert "error" not in expected, expected
    write(tmp_path / "configs/run.toml", text)
    requests = [json.dumps({"path": "configs/run.toml"}), "{",
                json.dumps({"text": text, "base": "."})]
    proc = subprocess.run([binary, "identity", "--batch"], cwd=tmp_path,
                          input="\n".join(requests) + "\n",
                          text=True, capture_output=True, check=True)
    first, malformed, last = map(json.loads, proc.stdout.splitlines())
    assert first == last == expected
    assert malformed["error"].startswith("config_error:")


def test_legacy_vectors(binary, tmp_path):
    assert FIXTURE["legacy_vectors"][0]["id"] == "goldens_v2_ids"
    root = ROOT / "spotlab/tests/golden"
    manifests = sorted(root.glob("*/manifest.json"))
    assert len(manifests) == 14
    for manifest in manifests:
        path = root / "fixtures" / (manifest.parent.name + ".toml")
        result = json.loads(subprocess.check_output([binary, "identity", path], cwd=ROOT))
        expected = json.loads(manifest.read_text())
        assert {key: result[key] for key in IDS} == {key: expected[key] for key in IDS}

    vector = next(v for v in FIXTURE["legacy_vectors"] if v["id"] == "v2_nonfinite_projection")
    cfg = tomllib.loads(FIXTURE["bases"][vector["base"]]["v2_toml"])
    cfg["timeouts"].update(tomllib.loads(f"{vector['field']} = {vector['literal']}"))
    materialize(tmp_path, vector["base"])
    result = single(binary, tomli_w.dumps(cfg), tmp_path)
    assert result["r"]["timeouts"][vector["field"]] is None
    assert result["run_id"] == id_of(cfg) == vector["run_id"]
    with pytest.raises(ValueError, match="TOML has no null"):
        id_of(dict(result["r"], schema="run.v3"))


def plan_record(root, cfg, key, inputs):
    plan = root / "plan"
    path = plan / f"{key}.toml"
    write(path, tomli_w.dumps(cfg))
    line = {"planner_key": key, "status": "planned", "mode": cfg["mode"], "toml": path.name}
    if inputs is not None:
        line["inputs"] = inputs
    with (plan / "plan.jsonl").open("a") as stream:
        stream.write(json.dumps(line) + "\n")
    write(plan / "plan.json", "{}")
    return line


@pytest.mark.parametrize("name", [n for n in PLANNER if n not in
                                    ("identity_batch_equals_single", "dedup_identical_cells", "relocated_merge")])
def test_planner_vectors(tmp_path, name):
    source = tmp_path / "source"
    cfg, _ = materialize(source)
    if name.startswith("stale_entry_v2") or name.startswith("v2_pre_id0"):
        cfg = tomllib.loads(FIXTURE["bases"]["pd"]["v2_toml"])
    inputs = snapshot_inputs(cfg, source, {})
    key = "planned"
    line = plan_record(tmp_path, cfg, key, None if name.startswith("v2_pre_id0") else inputs)
    entry = {"planner_key": key, "run_id": key, "inputs": inputs, "status": "ok"}
    plan = tmp_path / "plan"
    run_a = tmp_path / "a"
    write(run_a / "index.jsonl", json.dumps(entry) + "\n")
    if name == "v2_pre_id0_missing_fields":
        write(run_a / "index.jsonl", json.dumps(dict(entry, inputs={})) + "\n")
        for seed in ("0", "1", "2"):
            proc = subprocess.run(
                [sys.executable, "-m", "tools.planner", "merge-runs",
                 str(tmp_path / "merged"), str(run_a), "--plan", str(plan)],
                cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=seed),
                capture_output=True, text=True,
            )
            assert proc.returncode == 2
            assert proc.stderr.strip() == "error: stale_entry planned engine.model"
    elif name == "non_ok_entry_reused":
        assert runner.is_done(dict(entry, status="infeasible(packing)", run_id=None),
                              retry_errors=False, line=dict(line, schema="run.v3"))
    elif name in ("stale_success_reuse", "rehash_honours_relocation"):
        cwd = source
        if name == "rehash_honours_relocation":
            cwd = tmp_path / "relocated"
            shutil.copytree(source, cwd)
            cfg["workload"]["file"]["path"] = str(source / cfg["workload"]["file"]["path"])
            write(plan / line["toml"], tomli_w.dumps(cfg))
            write(plan / "plan.json", json.dumps({"options": {"root": str(source)}}))
            (cwd / "providers").mkdir(exist_ok=True)
        with (cwd / "spotlab/tests/golden/fixtures/w.jsonl").open("a") as stream:
            stream.write("\n")
        run = runner.Runner(runner.RunnerOptions(plan, run_a, root=cwd, bin=Path(sys.executable)))
        with pytest.raises(ValueError, match="plan_stale: workload.file") as exc:
            run.run()
        assert str(cwd) in str(exc.value)
    else:
        if name == "replan_then_merge_v3":
            write(plan / "plan.jsonl", "")
            plan_record(tmp_path, cfg, "new_key", inputs)
            pattern = "extra"
        elif name == "stale_entry_tampered_v3":
            entry["inputs"] = dict(inputs, provider={"kind": "file", "sha256": "0" * 64})
            write(run_a / "index.jsonl", json.dumps(entry) + "\n")
            pattern = "stale_entry planned provider"
        elif name == "stale_entry_v2_replan":
            with (source / "providers/aws.toml").open("a") as stream:
                stream.write("\n")
            write(plan / "plan.jsonl", "")
            plan_record(tmp_path, cfg, key, snapshot_inputs(cfg, source, {}))
            pattern = "stale_entry planned provider"
        else:
            assert name == "v2_pre_id0_shards_inconsistent"
            with (source / "providers/aws.toml").open("a") as stream:
                stream.write("\n")
            plan_record(tmp_path, cfg, "other", None)
            run_b = tmp_path / "b"
            write(run_b / "index.jsonl", json.dumps(dict(
                entry, planner_key="other", inputs=snapshot_inputs(cfg, source, {}))) + "\n")
            pattern = "inconsistent provider across shards"
        sources = [run_a, run_b] if name == "v2_pre_id0_shards_inconsistent" else [run_a]
        with pytest.raises(runner.RunMergeError, match=pattern):
            runner.merge_runs(tmp_path / "merged", sources, plan_dir=plan)


def test_dedup_identical_cells(binary, tmp_path):
    from tools.planner.plan.common import Options
    from tools.planner.plan.run_config import PlannedRun
    from tools.planner.plan.stages import resolve_run_identities

    assert PLANNER["dedup_identical_cells"]
    cfg, _ = materialize(tmp_path)
    second = dict(copy.deepcopy(cfg), split="selection")
    runs = {
        "a": PlannedRun("a", "planned", "", cfg, {"paired_cell": "first"}),
        "b": PlannedRun("b", "planned", "", second, {"paired_cell": "second"}),
    }
    opts = Options(tmp_path, tmp_path, tmp_path / "plan", spotlab_bin=binary)
    resolve_run_identities(runs, opts)
    assert list(runs) == [FIXTURE["bases"]["pd"]["expected_ids"]["run_id"]]
    assert next(iter(runs.values())).meta["also_cells"] == ["second"]


def test_relocated_merge_and_diagnostic_environment(binary, tmp_path):
    from tools.planner import outputs

    assert PLANNER["relocated_merge"]
    original_root = tmp_path / "original"
    cfg, _ = materialize(original_root)
    cfg["provider"]["path"] = str(original_root / cfg["provider"]["path"])
    text = tomli_w.dumps(cfg)
    copy_root = tmp_path / "relocated"
    shutil.copytree(original_root, copy_root)
    paths = [(original_root, copy_root)]
    manifest = single(binary, text, original_root)
    assert "error" not in manifest, manifest
    key = manifest["run_id"]
    plan_record(tmp_path, cfg, key, manifest["inputs"])
    for name, root, mapping in [("first", original_root, []), ("second", copy_root, paths)]:
        runs = tmp_path / name
        artifacts = runs / key
        execute = runner.relocate_paths(cfg, mapping)
        input_file = root / "config.toml"
        write(input_file, tomli_w.dumps(execute))
        if mapping:
            diagnostics = dict(SPOTLAB_FF_STEP_LOG=str(tmp_path / "steps"),
                               SPOTLAB_FF_PASS_LOG=str(tmp_path / "passes"),
                               SPOTLAB_FF_TRACE_PREEMPT="1",
                               INFERENCE_LAB_DUMP_AT="2000")
        else:
            diagnostics = {}
        subprocess.run([binary, "--outputs", "minimal", input_file, artifacts], cwd=root,
                       env=dict(os.environ, **diagnostics), check=True, capture_output=True)
        result = json.loads((artifacts / "manifest.json").read_text())
        assert result["run_id"] == key
        if mapping:
            write(artifacts / "relocated.toml", input_file.read_bytes())
            assert runner._restore_identity(artifacts, result, text, key) is None
            assert (artifacts / "run.toml").read_text() == text
            assert result["components"]["provider"]["file"] == cfg["provider"]["path"]
        entry = {"planner_key": key, "status": "ok", "run_id": key, "dir": key,
                 "inputs": manifest["inputs"], "meta": {}}
        write(runs / "index.jsonl", json.dumps(entry) + "\n")

    first, second = tmp_path / "first", tmp_path / "second"
    assert outputs.compare_core(first / key, second / key) == []
    runner.merge_runs(tmp_path / "merged", [first, second], plan_dir=tmp_path / "plan")
    assert (tmp_path / "merged" / key / "run.toml").read_text() == text


def test_multizone_a0_fixture_parity(binary):
    from tools.planner.ids import calib_key, matched_fleet_key

    a0 = FIXTURE["multizone_c1_vectors"]["a0_fixture"]
    path = ROOT / a0["path"]
    cfg = tomllib.loads(path.read_text())
    out = json.loads(subprocess.check_output([str(binary), "identity", str(path)], cwd=ROOT, text=True))
    assert {k: out[k] for k in ("run_id", "env_id", "candidate_id", "calib_key")} == a0["expected_ids"]
    assert id_of(out["r"]) == out["run_id"]
    assert calib_key(out["r"]) == out["calib_key"]
    assert snapshot_inputs(cfg, ROOT, {}) == out["inputs"] == a0["expected_inputs"]
    assert matched_fleet_key(out["r"], "spread3", 3) == matched_fleet_key(out["r"], "spread3", 3, "same_zone", "round_robin")
