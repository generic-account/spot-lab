"""Load the reviewed CP registry and match resolved slice-1 identities."""

from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import tomllib

from . import policies

REGISTRY_PATH = Path(__file__).with_suffix(".toml")
_FIELDS = tomllib.loads(Path(__file__).with_name("cp_support_fields.toml").read_text("utf-8"))
_CLASSES = ("artifact", "run", "launch", "metadata")
_DIGEST_EXCLUDED = {"row_digest", "launch", "status", "evidence"}
_DATA_REV = "aisim_data_rev"


def _matches_type(value, kind):
    if kind == "positive":
        return type(value) is int and 0 < value < 2**32
    if kind == "strings":
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    return isinstance(value, {"string": str, "bool": bool, "table": dict, "rows": list}[kind])


def _validate(table, required, label, optional=None):
    optional = optional or {}
    if not isinstance(table, dict):
        raise ValueError(f"{label}: expected table")
    for key, value in table.items():
        kind = required.get(key, optional.get(key))
        if kind is None:
            raise ValueError(f"{label}.{key}: unknown key")
        if not _matches_type(value, kind):
            raise ValueError(f"{label}.{key}: expected {kind}")
    for key in required:
        if key not in table:
            raise ValueError(f"{label}.{key}: missing key")


def _require(condition, field, reason):
    if not condition:
        raise ValueError(f"{field}: {reason}")


def _sha256(value):
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _validate_digest_value(value):
    if isinstance(value, str):
        value.encode("utf-8")
    elif type(value) is bool or (type(value) is int and -2**63 <= value < 2**63):
        return
    elif isinstance(value, list):
        for item in value:
            _validate_digest_value(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _require(isinstance(key, str), "row_digest", "expected string key")
            _validate_digest_value(key)
            _validate_digest_value(item)
    else:
        raise ValueError("row_digest: unsupported canonical JSON value")


def row_digest(row):
    payload = {key: value for key, value in row.items() if key not in _DIGEST_EXCLUDED}
    _validate_digest_value(payload)
    if isinstance(artifact := payload.get("artifact"), dict):
        # Preserve the pre-artifact row hash while binding the digests separately.
        payload["artifact"] = {
            key: "" if key in ("bin_sha256", "systems_digest") else value
            for key, value in artifact.items()
        }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _validate_row(row, label):
    required = {key: kind for cls in _CLASSES for key, kind in _FIELDS[cls].items()}
    optional = _FIELDS["optional_artifact"] | _FIELDS["optional_launch"]
    _validate(row, required, label, optional)
    for table in ("artifact", "launch"):
        _validate(row[table], _FIELDS[f"{table}_fields"], f"{label}.{table}")

    mla = row["backend"] == "FLASH_ATTN_MLA"
    _validate(row["launch_env"], _FIELDS["launch_env_fields"] if mla else {},
              f"{label}.launch_env")
    _require(row.get("mla_prefill_backend") == ("FLASH_ATTN" if mla else None),
             f"{label}.mla_prefill_backend", "invalid prefill backend")
    for key, value in row["launch_env"].items():
        _require(value == "0", f"{label}.launch_env.{key}", 'expected "0"')
    gqa = row["backend"] == "FLASH_ATTN"
    _require((row.get("fa_version") in (2, 3)) if gqa else "fa_version" not in row,
             f"{label}.fa_version", "invalid FlashAttention version")
    _require(row.get("dcp_skip_rule") == ("max_context_zero" if gqa else None),
             f"{label}.dcp_skip_rule", "invalid skip rule")
    for key, expected in {
        "runner": "v1", "connector": "none", "role": "aggregated", "pcp": 1,
        "interleave": 1, "dcp_comm": "ag_rs",
    }.items():
        _require(row[key] == expected, f"{label}.{key}", f"expected {expected}")
    _require(row["tp"] % row["dcp"] == 0, f"{label}.dcp", "must divide tp")
    if mla:
        for key, expected in {"b_phys": 16, "kv_dtype": "bfloat16",
                              "patches": ["A1", "A4"]}.items():
            _require(row[key] == expected, f"{label}.{key}", f"expected {expected}")
    _require(row["status"] in ("source_checked", "launch_verified", "excluded"),
             f"{label}.status", "unknown status")
    _require(mla or gqa or (row["backend"] == "B12X" and row["status"] == "excluded"),
             f"{label}.backend", "unsupported backend")
    launch = row["launch"]
    artifact = row["artifact"]
    promoted = row["status"] == "launch_verified"
    _require(launch["status"] in ("none", "launch_verified"),
             f"{label}.launch.status", "unknown launch status")
    for name, table, keys in (("launch", launch, ("log_sha256", "config_dump_sha256")),
                              ("artifact", artifact, ("bin_sha256", "systems_digest"))):
        for key in keys:
            value = table[key]
            _require(not value or _sha256(value), f"{label}.{name}.{key}",
                     "expected empty or lowercase SHA-256")
    _require(all(map(_sha256, launch["m1_records"])), f"{label}.launch.m1_records",
             "expected lowercase SHA-256 records")
    if promoted or launch["status"] == "launch_verified":
        _require(launch["status"] == "launch_verified" and all(
            launch[key] for key in ("log_sha256", "config_dump_sha256", "date", "m1_records")
        ), f"{label}.launch", "launch_verified needs promotion evidence")
    for key in _FIELDS["artifact_fields"]:
        if promoted or key not in ("bin_sha256", "systems_digest"):
            _require(bool(artifact[key]), f"{label}.artifact.{key}", "must be non-empty")
    for key in ("checkpoint", "checkpoint_revision", "precision", "gpu", "kv_dtype"):
        _require(bool(row[key]), f"{label}.{key}", "must be non-empty")
    for key in ("instance_types", "evidence"):
        _require(bool(row[key]) and all(row[key]), f"{label}.{key}",
                 "expected a non-empty array of non-empty strings")
    _require(bool(row["id"]), f"{label}.id", "empty tuple ID")
    _require(row["row_digest"] == row_digest(row), f"{label}.row_digest", "digest mismatch")


class Registry:
    """A validated registry. Match results are copies of the reviewed rows."""

    def __init__(self, text):
        data = tomllib.loads(text)
        _validate(data, _FIELDS["header"], "registry")
        for key, expected in {"schema": "cp_support.v1", "engine": "vllm",
                              "engine_version": "0.32.0"}.items():
            _require(data[key] == expected, f"registry.{key}", f"expected {expected}")
        self._engine_version = data["engine_version"]
        self._rows = {}
        for index, row in enumerate(data["tuple"]):
            _validate_row(row, f"tuple[{index}]")
            _require(row["id"] not in self._rows, f"tuple[{index}].id", "duplicate tuple ID")
            self._rows[row["id"]] = row

    def digests(self):
        return {id_: row_digest(row) for id_, row in self._rows.items()}

    def rows(self):
        """Return reviewed row copies for candidate discovery and expected identity lookup."""
        return deepcopy(self._rows)

    def match(self, observed):
        """Compare resolved run and artifact identities against one reviewed row."""
        required = _FIELDS["match"] | _FIELDS["artifact"] | {
            key: kind for key, kind in _FIELDS["run"].items() if key != "instance_types"
        }
        _validate(observed, required, "match")
        _validate(observed["artifact"], {
            key: kind for key, kind in _FIELDS["artifact_fields"].items() if key != _DATA_REV
        }, "match.artifact")
        _require(observed["engine_version"] == self._engine_version, "launch.engine_version",
                 "version mismatch")
        _require(not observed["dp_attention"], "run.dp_attention", "must be false")
        if observed["dcp"] > 1:
            _require(not observed["speculative"], "run.speculative", "unsupported with active DCP")
            _require(not observed["policy"].startswith("migrate_")
                     and observed["policy"] not in policies.MIGRATION_POLICIES,
                     "run.policy", "migration is unsupported with active DCP")
        row = self._rows.get(observed["id"])
        _require(row is not None, "metadata.id", "unknown tuple")
        _require(row["status"] != "excluded", "metadata.status", "excluded tuple")
        _require(row["backend"] == "FLASH_ATTN_MLA", "launch.backend", "outside slice 1")
        _require(not observed["headline"] or row["status"] == "launch_verified",
                 "metadata.status", "headline requires launch_verified")
        for cls in ("artifact", "run"):
            for key in _FIELDS[cls]:
                if key == "instance_types":
                    _require(observed["instance_type"] in row[key], "run.instance_types",
                             "instance type mismatch")
                elif key == "artifact":
                    for field, actual in observed[key].items():
                        expected = row[key][field]
                        _require(expected and actual == expected, f"artifact.{field}",
                                 "empty binding or mismatch")
                else:
                    _require(observed[key] == row[key], f"{cls}.{key}", "mismatch")
        return deepcopy(row)


def load_registry():
    """Load the checked-in registry. A run config cannot override this path."""
    return Registry(REGISTRY_PATH.read_text("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("match", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        registry = Registry(args.registry.read_text("utf-8"))
        result = (registry.match(tomllib.loads(args.match.read_text("utf-8")))
                  if args.match else registry.digests())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
