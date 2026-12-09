#!/usr/bin/env bash
# Runs the test suite at -vv -rA, where pytest prints mappings whole and shows a
# passing test's captured output (addopts' -ra alone hides it), and fails if
# a canary secret tests/conftest.py sets for every test appears anywhere in
# the output: whatever printed it would print a real key the same way. The
# output is shown only once the scan finds no canary, since output that holds
# one would hold a real key in full.
set -euo pipefail

# Both values tests/conftest.py sets: one under a secret's name, one under a
# name the child-env allowlist passes.
CANARIES=(scribe-canary-6c1e0f9b2d7a scribe-canary-3a8d5e2f1c94)
# Also set before pytest starts, so collection-time output (test IDs, skip
# reasons) would carry them too; the fixture sets the same values per test.
export SCRIBE_TEST_CANARY_API_KEY="${CANARIES[0]}"
export LC_SCRIBE_TEST_CANARY="${CANARIES[1]}"

log=$(mktemp)
trap 'rm -f "$log"' EXIT

status=0
echo "check-canary: running pytest -vv -rA; its output follows once scanned"
uv run pytest -vv -rA "$@" >"$log" 2>&1 || status=$?

for canary in "${CANARIES[@]}"; do
  found=0
  grep -qF "$canary" "$log" || found=$?
  if [ "$found" -eq 0 ]; then
    echo "check-canary: canary $canary (tests/conftest.py) appears in pytest's output ($(grep -cF "$canary" "$log") lines); a test prints an environment or a secret. The output is withheld; the failure report headers:" >&2
    grep -E '^_{3,} .+ _{3,}$' "$log" | head -20 >&2 || true
    exit 1
  elif [ "$found" -gt 1 ]; then
    echo "check-canary: could not read pytest's output to scan it (grep exit $found)" >&2
    exit 1
  fi
done
cat "$log"
exit "$status"
