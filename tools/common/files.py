"""File digests and trace metadata paths shared by adapters and the planner."""

import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    """Return the full hexadecimal SHA-256 digest of the raw file bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def trace_sidecar_path(path: str, *, replace_suffix: bool = False) -> str:
    """Derive the metadata path, optionally replacing an unrecognized suffix."""
    for suffix in (".jsonl.zst", ".jsonl"):
        if path.endswith(suffix):
            return path.removesuffix(suffix) + ".meta.json"
    if replace_suffix:
        return str(Path(path).with_suffix(".meta.json"))
    return path + ".meta.json"
