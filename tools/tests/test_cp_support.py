"""CLI parity and mutation coverage for cp_support.v1."""

from copy import deepcopy
from datetime import date, datetime, time
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from tools.planner import policies
from tools.planner.cp_support import REGISTRY_PATH, Registry, load_registry, row_digest

ROOT = REGISTRY_PATH.parents[2]
BIN = ROOT / "bin/spotlab-run"
PYTHON = [sys.executable, "-m", "tools.planner.cp_support"]
HEADER = {"schema": "cp_support.v1", "engine": "vllm", "engine_version": "0.32.0"}


def inline(value):
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key} = {inline(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(inline, value)) + "]"
    return json.dumps(value, ensure_ascii=False)


def leaves(table, path=()):
    for key, value in table.items():
        if isinstance(value, dict) and value:
            yield from leaves(value, (*path, key))
        else:
            yield (*path, key), value


def replace(table, path, value):
    result = deepcopy(table)
    target = result
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return result


def mutate(value):
    if type(value) is bool:
        return not value
    if type(value) is int:
        return value + 1
    if isinstance(value, list):
        return [*value, "changed"]
    if isinstance(value, dict):
        return {"unknown": "changed"}
    return value + "雪"


def fixture(id_="kimi-k2.5.h200_sxm.tp8.dcp2"):
    row = load_registry().rows()[id_]
    row["artifact"].update(bin_sha256="a" * 64, systems_digest="b" * 64)
    row["row_digest"] = row_digest(row)
    observed = {
        key: deepcopy(value) for key, value in row.items()
        if key not in {"instance_types", "backend", "mla_prefill_backend", "runner",
                       "connector", "launch_env", "row_digest", "launch", "status", "evidence",
                       "fa_version", "dcp_skip_rule"}
    }
    observed["artifact"].pop("aisim_data_rev")
    observed.update(engine_version=HEADER["engine_version"], headline=False,
                    instance_type=row["instance_types"][0], dp_attention=False,
                    speculative=False, policy="drain")
    return row, observed


class RegistryCases:
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.registry = Path(tmp.name) / "registry.toml"
        self.observed = Path(tmp.name) / "match.toml"

    def write(self, row, header=HEADER):
        data = {**header, "tuple": [row]}
        self.registry.write_text(
            "\n".join(f"{key} = {inline(value)}" for key, value in data.items()),
            encoding="utf-8",
        )
        return self.registry

    def test_every_registry_digest_and_unicode(self):
        expected = {r["id"]: r["row_digest"] for r in tomllib.loads(
            REGISTRY_PATH.read_text("utf-8"))["tuple"]}
        self.assertEqual(self.parity(REGISTRY_PATH), expected)
        row, observed = fixture()
        row["id"] = observed["id"] = '雪😀"\\\t'
        row["row_digest"] = row_digest(row)
        self.assertEqual(self.parity(self.write(row), observed), row)

    def test_mutate_each_row_field(self):
        rows = tomllib.loads(REGISTRY_PATH.read_text("utf-8"))["tuple"]
        tested = set()
        for row in rows:
            for path, original in leaves(row):
                if path in tested:
                    continue
                tested.add(path)
                updated = mutate(original)
                if path in (("launch", "log_sha256"), ("launch", "config_dump_sha256")):
                    updated = "a" * 64
                artifact_digest = path in (("artifact", "bin_sha256"), ("artifact", "systems_digest"))
                if artifact_digest:
                    updated = "c" * 64
                if path == ("launch", "m1_records"):
                    updated = ["a" * 64]
                changed = replace(row, path, updated)
                excluded = artifact_digest or path[0] in {"row_digest", "launch", "status", "evidence"}
                self.assertEqual(row_digest(changed) == row["row_digest"], excluded, path)
                # These are the legal digest-excluded evidence updates. Unknown enums
                # and a stale row_digest still fail schema validation.
                ok = excluded and path not in {("row_digest",), ("status",), ("launch", "status")}
                with self.subTest(path=path):
                    self.parity(self.write(changed), ok=ok)

    def test_mutate_each_bound_field(self):
        row, observed = fixture()
        self.assertEqual(self.parity(self.write(row), observed), row)
        for path, original in leaves(observed):
            changed = mutate(original)
            if path == ("policy",):
                changed = "jit_hybrid"
            key = path[0]
            if key == "artifact":
                field = ".".join(path)
            elif key == "instance_type":
                field = "run.instance_types"
            elif key == "engine_version":
                field = "launch.engine_version"
            elif key in ("id", "headline"):
                field = "metadata.id" if key == "id" else "metadata.status"
            elif key in ("role", "b_phys", "interleave", "prefix_caching",
                         "dp_attention", "speculative", "policy"):
                field = f"run.{key}"
            else:
                field = f"artifact.{key}"
            with self.subTest(path=path):
                self.parity(self.registry, replace(observed, path, changed), ok=False, field=field)

    def test_unknown_keys_and_header(self):
        row, observed = fixture()
        for parent in ((), ("artifact",), ("launch_env",), ("launch",)):
            with self.subTest(parent=parent):
                self.parity(self.write(replace(row, (*parent, "unknown"), "value")),
                            ok=False, field="unknown")
        for header in ({**HEADER, "unknown": "value"}, *(
            {**HEADER, key: mutate(value)} for key, value in HEADER.items()
        )):
            self.parity(self.write(row, header), ok=False)
        for parent in ((), ("artifact",)):
            self.parity(self.write(row), replace(observed, (*parent, "unknown"), "value"),
                        ok=False, field="unknown")
        self.write(row)
        self.registry.write_text(self.registry.read_text().replace(
            "tuple = [", f"tuple = [{inline(row)}, ", 1))
        self.parity(self.registry, ok=False, field="duplicate tuple ID")

    def test_status_and_missing_bindings(self):
        row, observed = fixture()
        for key in ("bin_sha256", "systems_digest"):
            pending = replace(row, ("artifact", key), "")
            pending["row_digest"] = row_digest(pending)
            self.parity(self.write(pending), replace(observed, ("artifact", key), ""),
                        ok=False, field=f"artifact.{key}")
        self.parity(self.write({**row, "status": "excluded"}), observed,
                    ok=False, field="metadata.status")
        headline = {**observed, "headline": True}
        self.parity(self.write(row), headline, ok=False, field="metadata.status")
        promoted = {**row, "status": "launch_verified"}
        self.parity(self.write(promoted), headline, ok=False, field="launch")
        promoted["launch"] = dict(status="launch_verified", log_sha256="c" * 64,
                                  config_dump_sha256="d" * 64, date="2026-12-04",
                                  m1_records=["e" * 64])
        self.assertEqual(self.parity(self.write(promoted), headline), promoted)

    def test_resigned_rows_still_need_slice_requirements(self):
        row, _ = fixture()
        for path, value in [
            (("runner",), "v2"), (("connector",), "nixl"), (("role",), "decode"),
            (("pcp",), 2), (("dcp",), 3), (("interleave",), 2), (("dcp_comm",), "a2a"),
            (("b_phys",), 32), (("kv_dtype",), "fp8"), (("patches",), ["A1"]),
            (("mla_prefill_backend",), "FLASHINFER"),
            (("launch_env", "VLLM_USE_DIRECT_DCP_Q_GATHER"), "1"),
            (("launch_env", "VLLM_USE_DIRECT_DCP_KV_GATHER"), "1"),
        ]:
            changed = replace(row, path, value)
            changed["row_digest"] = row_digest(changed)
            with self.subTest(path=path):
                self.parity(self.write(changed), ok=False, field=".".join(path))


    def test_launch_validation(self):
        row, _ = fixture()
        for status in ("source_checked", "excluded"):
            claimed = replace(row, ("launch", "status"), "launch_verified")
            self.parity(self.write({**claimed, "status": status}), ok=False,
                        field="launch: launch_verified needs promotion evidence")
        for key, bad in (("log_sha256", "garbage"), ("config_dump_sha256", "A" * 64),
                         ("m1_records", [""]), ("m1_records", ["garbage"])):
            with self.subTest(key=key, bad=bad):
                self.parity(self.write(replace(row, ("launch", key), bad)),
                            ok=False, field=f"launch.{key}")
        promoted = {**row, "status": "launch_verified", "launch": dict(
            status="launch_verified", log_sha256="a" * 64, config_dump_sha256="b" * 64,
            date="2026-12-04", m1_records=["c" * 64],
        )}
        for key in ("bin_sha256", "systems_digest", "aisim_data_rev"):
            with self.subTest(key=key):
                changed = replace(promoted, ("artifact", key), "")
                changed["row_digest"] = row_digest(changed)
                self.parity(self.write(changed), ok=False, field=f"artifact.{key}")

    def test_empty_identities(self):
        row, _ = fixture()
        paths = [(key,) for key in ("checkpoint", "checkpoint_revision", "precision", "gpu", "kv_dtype")]
        paths += [("artifact", key) for key in row["artifact"]
                  if key not in ("bin_sha256", "systems_digest")]
        cases = [(path, "") for path in paths]
        cases += [((key,), value) for key in ("instance_types", "evidence") for value in ([], [""])]
        for path, value in cases:
            with self.subTest(path=path, value=value):
                changed = replace(row, path, value)
                changed["row_digest"] = row_digest(changed)
                self.parity(self.write(changed), ok=False, field=".".join(path))

    def test_checked_in_nonrunnable_rows(self):
        for id_, row in load_registry().rows().items():
            if row["status"] == "excluded":
                reason = "metadata.status: excluded tuple"
            elif row["backend"] == "FLASH_ATTN":
                reason = "launch.backend: outside slice 1"
            else:
                continue
            _, observed = fixture(id_)
            with self.subTest(id=id_):
                self.parity(REGISTRY_PATH, observed, ok=False, field=reason)

    def test_active_dcp_policy_and_speculation_gates(self):
        active, observed = fixture()
        inactive, inactive_observed = fixture("kimi-k2.5.h200_sxm.tp8.dcp1")
        for policy in (*policies.MIGRATION_POLICIES, "migrate_future"):
            with self.subTest(policy=policy):
                self.parity(self.write(active), {**observed, "policy": policy},
                            ok=False, field="run.policy")
                self.assertEqual(self.parity(self.write(inactive), {
                    **inactive_observed, "policy": policy, "speculative": True,
                }), inactive)
        self.parity(self.write(active), {**observed, "speculative": True},
                    ok=False, field="run.speculative")


class PythonRegistryTests(RegistryCases, unittest.TestCase):
    def parity(self, registry, observed=None, *, ok=True, field=None):
        def check():
            parsed = Registry(registry.read_text("utf-8"))
            return parsed.digests() if observed is None else parsed.match(observed)

        if ok:
            return check()
        with self.assertRaises(ValueError) as error:
            check()
        if field:
            self.assertIn(field, str(error.exception))

    def test_load_registry_rows_are_copies(self):
        registry = load_registry()
        rows = registry.rows()
        id_ = "kimi-k2.5.h200_sxm.tp8.dcp1"
        rows[id_]["artifact"]["aisim_data_rev"] = ""
        expected = {r["id"]: r["row_digest"] for r in tomllib.loads(
            REGISTRY_PATH.read_text("utf-8"))["tuple"]}
        self.assertEqual(registry.digests(), expected)
        self.assertTrue(registry.rows()[id_]["artifact"]["aisim_data_rev"])

    def test_digest_canonical_vector_and_invalid_values(self):
        payload = {"z": {"𐀀": [-(2**63), True, 2**63 - 1],
                         "\ue000": '"\\/\b\f\n\r\t\x00\x1f\u2028e\u0301'},
                   "status": "ignored"}
        self.assertEqual(row_digest(payload),
                         "374bc513642ce2225599701274c15b98dd506f0d38b58a2d71174e6ec0b8ba1f")
        for value in (1.0, -0.0, 1e-5, 1e20, float("nan"), float("inf"), -float("inf"),
                      date(2026, 12, 4), time(1), datetime(2026, 12, 4), None,
                      -2**63 - 1, 2**63, {1: "bad key"}, "\ud800"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                row_digest({"nested": [{"x": value}]})

    def test_shared_migration_policies(self):
        row, observed = fixture()
        with patch.object(policies, "MIGRATION_POLICIES", (*policies.MIGRATION_POLICIES, "future_hybrid")):
            self.parity(self.write(row), {**observed, "policy": "future_hybrid"},
                        ok=False, field="run.policy")


@unittest.skipUnless(BIN.is_file(), "build bin/spotlab-run for CLI parity")
class RegistryCliTests(RegistryCases, unittest.TestCase):
    def parity(self, registry, observed=None, *, ok=True, field=None):
        args = [str(registry)]
        if observed is not None:
            self.observed.write_text(
                "\n".join(f"{key} = {inline(value)}" for key, value in observed.items()),
                encoding="utf-8",
            )
            args.append(str(self.observed))
        result = []
        for command in (PYTHON, [str(BIN), "--check-cp-support"]):
            proc = subprocess.run([*command, *args], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0 if ok else 1, proc.stderr)
            if field:
                self.assertIn(field, proc.stderr)
            result.append(json.loads(proc.stdout) if ok else None)
        self.assertEqual(*result)
        return result[0]
