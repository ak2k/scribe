#!/usr/bin/env bash
# The gitleaks scan CI runs, by GitHub event name: gitleaks-ci.sh <event>.
# Run from the root of a full-history checkout.
set -euo pipefail

event=${1:?usage: gitleaks-ci.sh <event-name>}
case "$event" in
*) opts=() ;;
esac
exec gitleaks detect --source . --redact --no-banner -v "${opts[@]}"
