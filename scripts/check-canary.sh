#!/usr/bin/env bash
# Runs the test suite at -vv, where pytest prints mappings whole, and fails if
# a canary secret tests/conftest.py sets for every test appears anywhere in
# the output: whatever printed it would print a real key the same way.
set -euo pipefail

# Both values tests/conftest.py sets: one under a secret's name, one under a
# name the child-env allowlist passes.
CANARIES=(scribe-canary-6c1e0f9b2d7a scribe-canary-3a8d5e2f1c94)

log=$(mktemp)
trap 'rm -f "$log"' EXIT

status=0
uv run pytest -vv "$@" 2>&1 | tee "$log" || status=$?

for canary in "${CANARIES[@]}"; do
  if grep -qF "$canary" "$log"; then
    echo "check-canary: canary $canary (tests/conftest.py) appears in pytest's output ($(grep -cF "$canary" "$log") lines); a test prints an environment or a secret" >&2
    exit 1
  fi
done
exit "$status"
