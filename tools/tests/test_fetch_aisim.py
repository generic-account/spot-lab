"""Exercise patch refresh against a disposable AISim checkout without network."""

import hashlib
import os
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def test_fetch_reapplies_changed_patches_and_preserves_noop(tmp_path):
    aisim = tmp_path / "aisim"
    aisim.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(aisim), *args], text=True)

    git("init", "-q")
    tracked = aisim / "tracked.txt"
    tracked.write_text("base\n")
    git("add", "tracked.txt")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "base")
    head = git("rev-parse", "HEAD").strip()

    tools = tmp_path / "tools"
    tools.mkdir()
    script = tools / "fetch_aisim.sh"
    script.write_text(re.sub(r"(?m)^AISIM_REV=.*$", f"AISIM_REV={head}",
                             (ROOT / "tools/fetch_aisim.sh").read_text()))
    patches = tmp_path / "patches"
    patches.mkdir()
    first = patches / "aisim-A1.patch"
    second = patches / "aisim-A4.patch"
    first.write_text("--- a/tracked.txt\n+++ b/tracked.txt\n@@ -1 +1 @@\n-base\n+first\n")
    second.write_text("--- a/tracked.txt\n+++ b/tracked.txt\n@@ -1 +1,2 @@\n first\n+second\n")

    def fetch(*, check=True, **overrides):
        return subprocess.run(["bash", str(script)], check=check, capture_output=True, text=True,
                              env={**os.environ, "AISIM_DIR": str(aisim), "AISIM_URL": "/does-not-exist",
                                   **overrides})

    fetch()
    assert tracked.read_text() == "first\nsecond\n"
    stamp = aisim / ".git/spotlab-patches.sha256"
    assert hashlib.sha256(first.read_bytes()).hexdigest() in stamp.read_text()

    untracked = aisim / "untracked"
    untracked.touch()
    mtime = tracked.stat().st_mtime_ns
    fetch()
    assert untracked.exists()
    assert tracked.stat().st_mtime_ns == mtime

    first.write_text(first.read_text().replace("+first", "+revised"))
    second.write_text(second.read_text().replace(" first", " revised"))
    other = tmp_path / "other"
    git("clone", "-q", str(aisim), str(other))
    (other / "tracked.txt").write_text("local edit\n")
    (other / "sentinel").touch()
    fetch(GIT_DIR=str(other / ".git"), GIT_WORK_TREE=str(other),
          GIT_INDEX_FILE=str(other / ".git/index"))
    assert (other / "tracked.txt").read_text() == "local edit\n"
    assert (other / "sentinel").exists()
    assert tracked.read_text() == "revised\nsecond\n"
    assert not untracked.exists()
    assert hashlib.sha256(first.read_bytes()).hexdigest() in stamp.read_text()


    untracked.touch()
    link = tmp_path / "linked-aisim"
    link.symlink_to(aisim, target_is_directory=True)
    result = fetch(check=False, AISIM_DIR=f"{link}/")
    assert result.returncode != 0 and "symlink" in result.stderr
    assert untracked.exists()
    assert tracked.read_text() == "revised\nsecond\n"

    worktree = tmp_path / "aisim-worktree"
    git("worktree", "add", "-q", "--detach", str(worktree), head)
    fetch(AISIM_DIR=str(worktree))
    assert (worktree / "tracked.txt").read_text() == "revised\nsecond\n"

    git("add", "tracked.txt")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "wrong HEAD")
    untracked.unlink()
    wrong_head = git("rev-parse", "HEAD")
    first.write_text(first.read_text().replace("+revised", "+next"))
    before_stamp = stamp.read_bytes()
    result = fetch(check=False)
    assert result.returncode != 0 and "is not at" in result.stderr
    assert git("rev-parse", "HEAD") == wrong_head
    assert git("status", "--porcelain") == ""
    assert tracked.read_text() == "revised\nsecond\n"
    assert stamp.read_bytes() == before_stamp
