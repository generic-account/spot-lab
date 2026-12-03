"""Locations shared by the SpotLab command-line tools."""

import os
import subprocess
from pathlib import Path


def repo_root() -> Path:
    """The source checkout, unless overridden by SPOTLAB_ROOT."""
    override = os.environ.get("SPOTLAB_ROOT")
    return Path(override).resolve() if override else Path(__file__).resolve().parents[1]


def main_checkout(root: Path) -> Path:
    """Find the main checkout from a linked worktree, including one outside the repo."""
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=root, stderr=subprocess.DEVNULL, text=True,
        ).rstrip("\n")
    except (OSError, subprocess.CalledProcessError):
        return root
    return Path(common).parent


def data_root(root: Path | None = None) -> Path:
    """Return the directory containing data/, honoring SPOTLAB_DATA_ROOT."""
    override = os.environ.get("SPOTLAB_DATA_ROOT")
    if override:
        return Path(override).resolve()
    root = repo_root() if root is None else root
    return root if (root / "data").is_dir() else main_checkout(root)
