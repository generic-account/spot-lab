#!/usr/bin/env bash
# (Re)capture the golden traces and core artifacts (docs/design/outputs.md §8, WP G).
#
#   bash tools/goldens/capture.sh            # from a clean checkout of the commit to capture
#
#   GOLDEN_ONLY=avail_windows bash tools/goldens/capture.sh
#
# Runs spotlab/tests/golden.rs::golden_capture (#[ignore]), which runs every fixture in
# spotlab/tests/golden/fixtures/ with this checkout's spotlab-run (built by cargo for the test)
# (or only the named one after verifying the others), and rewrites spotlab/tests/golden/<fixture>/ and GOLDEN.json (source commit, per-fixture wall
# time and size). Then check: bash tools/goldens/capture.sh --verify (golden_reproduces).
#
# Capture only from a commit whose simulation the goldens are meant to pin (before WP R of the
# outputs design); a later build must reproduce them, not overwrite them.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if [[ "${1:-}" == "--verify" ]]; then
    exec tools/cargo_shared.sh test --profile sim -p spotlab --test golden -- golden_reproduces
fi
if [[ "${GOLDEN_ALLOW_DIRTY:-}" != 1 ]] && ! git diff --quiet HEAD --; then
    echo "error: uncommitted changes; commit first (GOLDEN_ALLOW_DIRTY=1 overrides)" >&2
    exit 1
fi
tools/cargo_shared.sh test --profile sim -p spotlab --test golden -- --ignored golden_capture --nocapture
du -sh spotlab/tests/golden
