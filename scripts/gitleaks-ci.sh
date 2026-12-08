#!/usr/bin/env bash
# The gitleaks scan CI runs, by GitHub event name: gitleaks-ci.sh <event>.
# Run from the root of a full-history checkout.
set -euo pipefail

event=${1:?usage: gitleaks-ci.sh <event-name>}
# Diff merge commits, and ignore diff attributes and drivers the scanned
# commits can set themselves, so neither hides a token (as .githooks/pre-push).
# gitleaks splits these on single spaces.
base="--root --diff-merges=separate --text --no-textconv --no-ext-diff --full-history"
case "$event" in
# A pull_request checkout is the PR's merge commit, whose history is main's
# plus the PR's own commits. Scanning only that keeps a finding on some other
# branch from turning every open PR red; pushes to main still scan all refs.
pull_request) revs=HEAD ;;
*) revs=--all ;;
esac
exec gitleaks git --log-opts="$base $revs" --redact --no-banner -v .
