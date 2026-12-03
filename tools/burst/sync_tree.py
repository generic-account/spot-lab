"""Mirror a source checkout into a fixed build directory by content.

    python tools/burst/sync_tree.py SRC DST [--exclude NAME ...]

Burst unpacks every run's checkout at a new path. Building there would put a new path into
RUSTFLAGS (--remap-path-prefix), the dep-info files and the debug info each run, so Cargo
would rebuild everything against the warm CARGO_TARGET_DIR and the binary's bytes (its
sha256 pin) would depend on the worker. Building from one fixed DST avoids both.

Files whose bytes changed are rewritten (fresh mtime, so Cargo's mtime-based freshness
check sees them as newer than any cached artifact); unchanged files keep their old mtime;
files gone from SRC are deleted. Top-level names in --exclude (and symlinks) are neither
copied nor deleted, so DST may hold its own links (third_party/aisim, data). Prints
"<changed> <deleted>" counts.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def _same(a: Path, b: Path) -> bool:
    if not b.is_file() or b.is_symlink() or a.stat().st_size != b.stat().st_size:
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def _files(root: Path, exclude: set) -> set:
    out = set()
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        if rel == Path("."):
            dirnames[:] = [d for d in dirnames if d not in exclude]
            filenames = [f for f in filenames if f not in exclude]
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
        out.update(rel / f for f in filenames if not (Path(dirpath) / f).is_symlink())
    return out


def sync(src: Path, dst: Path, exclude: set) -> tuple:
    src_files = _files(src, exclude)
    dst.mkdir(parents=True, exist_ok=True)
    changed = deleted = 0
    for rel in sorted(src_files):
        s, d = src / rel, dst / rel
        if not _same(s, d):
            d.parent.mkdir(parents=True, exist_ok=True)
            if d.is_symlink() or d.exists():
                d.unlink()
            shutil.copyfile(s, d)
            shutil.copymode(s, d)
            changed += 1
    for rel in sorted(_files(dst, exclude) - src_files):
        (dst / rel).unlink()
        deleted += 1
    return changed, deleted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args()
    changed, deleted = sync(a.src.resolve(), a.dst, set(a.exclude))
    print(changed, deleted)


if __name__ == "__main__":
    main()
