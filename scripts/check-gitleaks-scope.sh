#!/usr/bin/env bash
# Hermetic check of what scripts/gitleaks-ci.sh scans per event, with the real
# gitleaks: a PR scan covers the PR's commits and main, and is not turned red
# by a finding on some other branch; every other event scans all refs. Needs
# git and gitleaks on PATH.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
SCAN="$REPO_ROOT/scripts/gitleaks-ci.sh"
command -v gitleaks >/dev/null || {
  echo "check-gitleaks-scope: gitleaks not on PATH" >&2
  exit 2
}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
export HOME="$WORK/home"
mkdir -p "$HOME"
# Without these, git --global writes to an existing $XDG_CONFIG_HOME/git/config.
export GIT_CONFIG_GLOBAL="$HOME/.gitconfig"
unset XDG_CONFIG_HOME
export GIT_CONFIG_NOSYSTEM=1
git config --global user.email t@t && git config --global user.name t
git config --global init.defaultBranch main

# Built at run time so no token-shaped string is tracked in this repo.
token() {
  printf 'ghp_%s' "$(LC_ALL=C tr -dc 'A-Za-z0-9' </dev/urandom | head -c 36)"
}

pass=0
fail=0
check() { # check <name> <want: clean|leak> <result of scan>
  local got=$3
  if [ "$2" = "$got" ]; then
    pass=$((pass + 1))
    printf 'ok   %s\n' "$1"
  else
    fail=$((fail + 1))
    printf 'FAIL %s (want %s, got %s)\n' "$1" "$2" "$got" >&2
  fi
}
scan() { # scan <repo> <event> — clean, leak, or error and its status
  local out rc=0
  out=$(cd "$1" && "$SCAN" "$2" 2>&1) || rc=$?
  # A git error can end a scan with either status and a "no leaks" summary,
  # so an error line or a partial scan is an error whatever the status says.
  if printf '%s' "$out" | grep -q -e 'ERR' -e 'partial scan'; then
    echo "error $rc"
  elif [ "$rc" = 0 ] && printf '%s' "$out" | grep -q 'no leaks found'; then
    echo clean
  elif [ "$rc" = 1 ] && printf '%s' "$out" | grep -q 'leaks found: [1-9]'; then
    echo leak
  else
    echo "error $rc"
  fi
}
commit_file() { # commit_file <repo> <file> <content>
  printf '%s\n' "$3" >"$1/$2"
  git -C "$1" add "$2"
  git -C "$1" commit -qm "add $2"
}

# fixture <dir> <where the token goes: none|other|pr|pr-attr|pr-merge|main|
# main-ignored|main-late|stacked>. Leaves the repo
# detached at a merge of branch pr into main, as a pull_request checkout is.
fixture() {
  local r=$1 leak=$2
  mkdir -p "$r"
  git -C "$r" init -q
  commit_file "$r" readme.txt hello
  git -C "$r" branch pr
  git -C "$r" branch feature
  if [ "$leak" = other ]; then
    # Reachable only as a fetched remote branch, as in CI's checkout.
    git -C "$r" switch -q --detach main
    commit_file "$r" config.txt "token = $(token)"
    git -C "$r" update-ref refs/remotes/origin/other HEAD
  fi
  git -C "$r" switch -q pr
  case "$leak" in
  pr) commit_file "$r" feature.txt "token = $(token)" ;;
  pr-attr)
    # A PR can mark its own files -diff, which hides them from a plain git log -p.
    commit_file "$r" .gitattributes "*.md -diff"
    commit_file "$r" notes.md "token = $(token)"
    ;;
  pr-merge)
    # The token exists only in a merge resolution inside the PR, which a plain
    # git log -p never diffs.
    commit_file "$r" feature.txt feature
    git -C "$r" switch -q -c side main
    commit_file "$r" side.txt side
    git -C "$r" switch -q pr
    git -C "$r" merge -q --no-commit side >/dev/null 2>&1
    printf 'token = %s\n' "$(token)" >>"$r/side.txt"
    git -C "$r" add side.txt
    git -C "$r" commit -qm "merge side"
    ;;
  *) commit_file "$r" feature.txt feature ;;
  esac
  git -C "$r" switch -q main
  case "$leak" in
  main | stacked) commit_file "$r" config.txt "token = $(token)" ;;
  main-ignored)
    # Main gained a finding after the PR forked, and ignored it by fingerprint.
    commit_file "$r" config.txt "token = $(token)"
    printf '%s:config.txt:github-pat:1\n' "$(git -C "$r" rev-parse HEAD)" >"$r/.gitleaksignore"
    git -C "$r" add .gitleaksignore
    git -C "$r" commit -qm "ignore the config.txt finding"
    ;;
  *) commit_file "$r" main.txt "main moved on" ;;
  esac
  # A stacked PR targets another branch, which has not merged main's finding.
  local base=main
  [ "$leak" = stacked ] && base=feature
  git -C "$r" switch -q --detach "$base"
  git -C "$r" merge -q --no-ff -m "Merge pr into $base" pr
  if [ "$leak" = main-late ]; then
    # Main moved on after GitHub made the merge ref, before the checkout fetched.
    local merge
    merge=$(git -C "$r" rev-parse HEAD)
    git -C "$r" switch -q main
    commit_file "$r" late.txt "token = $(token)"
    git -C "$r" switch -q --detach "$merge"
  fi
  git -C "$r" update-ref refs/remotes/origin/main main
}

for leak in none other pr pr-attr pr-merge main main-ignored main-late stacked; do
  fixture "$WORK/$leak" "$leak"
done

check "sanity: clean fixture, pull_request scan" clean "$(scan "$WORK/none" pull_request)"
check "sanity: clean fixture, push scan" clean "$(scan "$WORK/none" push)"
check "pull_request: a finding on another branch does not red the PR" clean "$(scan "$WORK/other" pull_request)"
check "push: a finding on another branch reds the all-refs scan" leak "$(scan "$WORK/other" push)"
check "workflow_dispatch: a finding on another branch reds the all-refs scan" leak "$(scan "$WORK/other" workflow_dispatch)"
check "pull_request: a finding in the PR's own commit reds the PR" leak "$(scan "$WORK/pr" pull_request)"
check "pull_request: a finding main gained after the PR forked reds the PR" leak "$(scan "$WORK/main" pull_request)"
check "pull_request: a finding main ignores does not red the PR" clean "$(scan "$WORK/main-ignored" pull_request)"
check "pull_request: a finding main gained after the merge ref was made reds the PR" leak "$(scan "$WORK/main-late" pull_request)"
check "pull_request: a finding on main reds a PR stacked on another branch" leak "$(scan "$WORK/stacked" pull_request)"
git -C "$WORK/none" switch -q main
check "pull_request: a checkout that is not a merge is refused" "error 2" "$(scan "$WORK/none" pull_request)"
for event in pull_request push; do
  check "$event: a finding in a file the PR marks -diff reds the scan" leak "$(scan "$WORK/pr-attr" "$event")"
  check "$event: a finding only in a PR merge resolution reds the scan" leak "$(scan "$WORK/pr-merge" "$event")"
done

printf '%d passed, %d failed\n' "$pass" "$fail"
[ "$fail" = 0 ]
