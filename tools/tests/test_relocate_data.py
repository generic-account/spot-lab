import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "relocate_data.py"


@pytest.mark.parametrize("old_data_directory", [False, True])
def test_relocate_data(tmp_path, old_data_directory):
    old = tmp_path / "old checkout"
    new = tmp_path / "new checkout"
    data = new / "data"
    marker = "vendor/aisim_data_cache/systems/local-test/.aisim-default-systems.json"
    cache = "validation/benchmarks/spec/test.kv.json"
    source = "vendor/aisim_data_cache/ai-dynamo__aisim-data/revision"
    spec = "validation/benchmarks/spec/test.bin"
    run = "validation/ff-test/replay"
    params = run + "/params.json"
    aisim = run + "/aisim.yaml"
    il = data / run / "il.toml"
    old_model = old / ".claude/worktrees/agent-old/catalog/models/test.toml"
    old_trace = old / "data/workloads/test.jsonl"
    draft = old / "data/vendor/draft.json"
    marker_payload = {"root": str(old / "data" / source), "source": "local"}
    cache_payload = {"spec": str(old / "data" / spec), "kv_blocks": 12, "note": str(old / "data")}
    params_payload = {"il_model": str(old_model), "speculation": {"draft_config": str(draft)}}
    aisim_payload = {"traffic": {"source": {"paths": [str(old_trace), "relative.jsonl"]}}}
    unchanged = {
        "runs/trial/" + marker: marker_payload,
        "validation/trial/out/" + marker: marker_payload,
        "figures/" + marker: marker_payload,
        "workloads/test.meta.json": {"source": str(old / "data" / "raw" / "input.jsonl")},
        "validation/benchmarks/spec/manifest.json": cache_payload,
        "validation/benchmarks/spec/relative.kv.json": {"spec": spec},
        "validation/ff-test/out/params.json": params_payload,
        run + "/out/params.json": params_payload,
        run + "/manifest.json": cache_payload,
    }
    # Outside old data/, but inside the old checkout: rebased only when --old names the checkout.
    near = "validation/benchmarks/spec/near-match.kv.json"
    near_payload = {"spec": str(old / "data-other" / spec)}
    if old_data_directory:
        unchanged[near] = near_payload
    inputs = {marker: marker_payload, cache: cache_payload, params: params_payload, aisim: aisim_payload}
    for name, doc in {**inputs, **unchanged, near: near_payload}.items():
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    il.write_text(f'workload = "{old_trace}" # input\n# file = "{old_trace}"\nmodel = \'{old_model}\'\n')

    alias = data / "validation/benchmarks/spec/aliased.kv.json"
    alias.symlink_to(data / "validation/benchmarks/spec/manifest.json")

    def relocate(*mode):
        prefix = old / "data" if old_data_directory else old
        return subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--data-root", str(new), "--old", str(prefix), *mode],
            cwd=tmp_path, check=True, capture_output=True, text=True,
            env={**os.environ, "SPOTLAB_ROOT": str(new)},
        ).stdout

    dry_run = relocate()
    assert marker in dry_run
    assert cache in dry_run
    expected_changes = 5 if old_data_directory else 8
    assert f"{expected_changes} path(s) would change" in dry_run
    assert {name: json.loads((data / name).read_text()) for name in inputs} == inputs
    assert relocate("--dry-run") == dry_run
    assert f"{expected_changes} path(s) updated" in relocate("--apply")
    assert json.loads((data / marker).read_text()) == {**marker_payload, "root": str(data / source)}
    assert json.loads((data / cache).read_text()) == {**cache_payload, "spec": str(data / spec)}
    model = old_model if old_data_directory else new / "catalog/models/test.toml"
    assert json.loads((data / params).read_text()) == {
        "il_model": str(model), "speculation": {"draft_config": str(data / "vendor/draft.json")},
    }
    trace = str(data / "workloads/test.jsonl")
    assert json.loads((data / aisim).read_text()) == {"traffic": {"source": {"paths": [trace, "relative.jsonl"]}}}
    assert tomllib.loads(il.read_text()) == {"workload": trace, "model": str(model)}
    assert f'# file = "{old_trace}"' in il.read_text()
    if not old_data_directory:
        assert json.loads((data / near).read_text()) == {"spec": str(new / "data-other" / spec)}
    assert all((data / name).read_text() == json.dumps(doc) + "\n" for name, doc in unchanged.items())
    assert alias.is_symlink()
    assert "0 path(s) would change" in relocate()
