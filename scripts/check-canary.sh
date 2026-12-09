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
# the list is read a line at a time. GIT_CONFIG_KEY_<n> holds a git setting's
# name, not a secret, and git rejects any other value there.
# awk's ENVIRON, since bash built without completion (as Nix builds it) has no compgen.
pairs=$(awk -v c="${CANARIES[0]}" 'BEGIN { for (n in ENVIRON) { v = ENVIRON[n]
  if (toupper("_" n "_") ~ /_(TOKEN|PASSWORD|SECRET|KEY|CREDENTIALS?|OIDC)_/ && n !~ /^GIT_CONFIG_KEY_[0-9]+$/) print n "=" c
  else if (gsub(/:\/\/[^\/ \t\n]+@/, "://" c "@", v)) print n "=" (index(v, "\n") ? c : v) } }') || {
  echo "check-canary: could not list the inherited keys to mask them; pytest is not run" >&2
  exit 1
}
masked=()
while IFS= read -r pair; do
  [ -z "$pair" ] || masked+=("$pair")
done <<<"$pairs"

log=$(mktemp)
trap 'rm -f "$log"' EXIT

# The last value of an option wins, and pytest reads PYTEST_ADDOPTS before its
# command line, so the options after "$@" below override any, there or in "$@",
# that would turn off the passes summary the scan reads; no option undoes
# --no-summary.
case " ${PYTEST_ADDOPTS-} $* " in
  *[[:space:]]--no-summary[[:space:]]*)
    echo "check-canary: PYTEST_ADDOPTS or an option holds --no-summary, which hides the output the check scans" >&2
    exit 1
    ;;
esac

status=0
echo "check-canary: running pytest -vv -rA; its output follows once scanned"
# uv would add an env file's variables (UV_ENV_FILE) after the mask above.
uv run --no-env-file env ${masked[@]+"${masked[@]}"} pytest -vv "$@" -rA --tb=auto --show-capture=all >"$log" 2>&1 || status=$?

for canary in "${CANARIES[@]}"; do
  found=0
  grep -qF "$canary" "$log" || found=$?
  if [ "$found" -eq 0 ]; then
    # No line of the output, a section header included: a test can print any line.
    echo "check-canary: canary $canary (tests/conftest.py) appears in pytest's output ($(grep -cF "$canary" "$log") lines); a test prints an environment or a secret. The output is withheld." >&2
    exit 1
  elif [ "$found" -gt 1 ]; then
    echo "check-canary: could not read pytest's output to scan it (grep exit $found)" >&2
    exit 1
  fi
done
cat "$log"
exit "$status"
