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

# pytest gets the canary in every inherited variable named as a secret (the words
# src/scribe/parakeet.py withholds from children) and in place of the user and
# password of any URL (an index or proxy URL carries a password under another
# name), so a test that prints one key prints a canary, not the key; uv itself
# keeps the real values. A value with a line break becomes the canary whole, as
# the list is read a line at a time.
# awk's ENVIRON, since bash built without completion (as Nix builds it) has no compgen.
masked=()
while IFS= read -r pair; do
  masked+=("$pair")
done < <(awk -v c="${CANARIES[0]}" 'BEGIN { for (n in ENVIRON) { v = ENVIRON[n]
  if (toupper("_" n "_") ~ /_(TOKEN|PASSWORD|SECRET|KEY|CREDENTIALS?|OIDC)_/) print n "=" c
  else if (gsub(/:\/\/[^\/ \t\n]+@/, "://" c "@", v)) print n "=" (index(v, "\n") ? c : v) } }')

log=$(mktemp)
trap 'rm -f "$log"' EXIT

# PYTEST_ADDOPTS could turn off the passes summary the scan reads (--tb=no,
# --show-capture=no, --no-summary); options to this script still apply.
unset PYTEST_ADDOPTS

status=0
echo "check-canary: running pytest -vv -rA without PYTEST_ADDOPTS; its output follows once scanned"
uv run env ${masked[@]+"${masked[@]}"} pytest -vv -rA "$@" >"$log" 2>&1 || status=$?

for canary in "${CANARIES[@]}"; do
  found=0
  grep -qF "$canary" "$log" || found=$?
  if [ "$found" -eq 0 ]; then
    echo "check-canary: canary $canary (tests/conftest.py) appears in pytest's output ($(grep -cF "$canary" "$log") lines); a test prints an environment or a secret. The output is withheld; the report sections that hold a canary:" >&2
    # Only the sections that hold one: under -rA most headers belong to clean passing
    # tests. A header loses its parameter id, which may be built from the environment,
    # and is not printed at all if it still holds a canary.
    awk -v cs="${CANARIES[*]}" '
      function held(s,  i) { for (i in all) if (index(s, all[i])) return 1; return 0 }
      BEGIN { split(cs, all, " "); h = "(outside any report section)" }
      # pytest pads a title that fills the width with one character a side.
      /^=+ .* =+$/ { h = "(outside any report section)" }
      /^_+ .+ _+$/ { h = $0; sub(/\[.*\] /, " ", h); if (held(h)) h = "(a report section header that holds it)" }
      held($0) && !seen[h]++ { print h }
    ' "$log" | head -20 >&2 || true
    exit 1
  elif [ "$found" -gt 1 ]; then
    echo "check-canary: could not read pytest's output to scan it (grep exit $found)" >&2
    exit 1
  fi
done
cat "$log"
exit "$status"
