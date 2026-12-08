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
# A pull_request checkout is GitHub's merge of the PR head (HEAD^2) into its
# base (HEAD^1). Scanning those and main as fetched, which can be newer than
# HEAD^1 or not HEAD^1's branch at all, keeps a finding on some other branch
# from turning every open PR red; pushes to main still scan all refs. The
# merge commit itself is left out: its diff against the PR head repeats main's
# findings under a sha that changes every run, so no ignore entry matches them.
pull_request)
  revs="HEAD^1 HEAD^2 refs/remotes/origin/main"
  # gitleaks reports a revision git cannot read as a clean scan of nothing.
  for rev in $revs; do
    if ! git rev-parse --verify --quiet "$rev^{commit}" >/dev/null; then
      echo "gitleaks-ci: no commit $rev; a pull_request scan needs the PR's merge ref and a full fetch of main" >&2
      exit 2
    fi
  done
  ;;
*) revs=--all ;;
esac
exec gitleaks git --log-opts="$base $revs" --redact --no-banner -v .
