#!/usr/bin/env bash
# Runs the test suite at -vv, where pytest prints mappings whole, and fails if
# the canary secret tests/conftest.py sets for every test appears anywhere in
# the output: whatever printed it would print a real key the same way.
set -euo pipefail

CANARY_NAME=SCRIBE_TEST_CANARY_API_KEY
CANARY=scribe-canary-6c1e0f9b2d7a

log=$(mktemp)
trap 'rm -f "$log"' EXIT

status=0
uv run pytest -vv "$@" 2>&1 | tee "$log" || status=$?

if grep -qF "$CANARY" "$log"; then
  echo "check-canary: the value of $CANARY_NAME appears in pytest's output ($(grep -cF "$CANARY" "$log") lines); a test prints the environment or a secret" >&2
  exit 1
fi
exit "$status"
