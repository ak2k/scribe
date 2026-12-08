#!/usr/bin/env bash
# The gitleaks scan CI runs, by GitHub event name: gitleaks-ci.sh <event>.
# Run from the root of a full-history checkout.
set -euo pipefail

event=${1:?usage: gitleaks-ci.sh <event-name>}
case "$event" in
# A pull_request checkout is the PR's merge commit, whose history is main's
# plus the PR's own commits. Scanning only that keeps a finding on some other
# branch from turning every open PR red; pushes to main still scan all refs.
pull_request) opts=("--log-opts=--full-history HEAD") ;;
*) opts=() ;;
esac
exec gitleaks detect --source . --redact --no-banner -v "${opts[@]}"
