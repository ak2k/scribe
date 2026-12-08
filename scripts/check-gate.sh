#!/usr/bin/env bash
# Hermetic regression matrix for the pre-push gate (.githooks/pre-push) and
# its guarded installer (.githooks/install). Every scenario here pins a
# behavior a review round proved breakable; a failure means a closed hole
# reopened. Needs only git, bash, sh, and coreutils — the two heavy gates
# (`make check`, `nix flake check`) are PATH-shimmed recorders, so the matrix
# runs in seconds anywhere: `./scripts/check-gate.sh`, CI, or the flake's
# `checks.gate` sandbox.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
export HOME="$WORK/home" # isolate global git config
mkdir -p "$HOME"
# Without these, git --global writes to an existing $XDG_CONFIG_HOME/git/config.
export GIT_CONFIG_GLOBAL="$HOME/.gitconfig"
unset XDG_CONFIG_HOME
export GIT_CONFIG_NOSYSTEM=1
# A developer's own term list must not leak into (or decide) the scenarios.
unset SCRIBE_PRIVATE_TERMS
git config --global user.email t@t && git config --global user.name t
git config --global init.defaultBranch main

Z40=$(printf '0%.0s' $(seq 40))
Z64=$(printf '0%.0s' $(seq 64))
pass=0
fail=0
ok() {
  pass=$((pass + 1))
  printf 'ok   %s\n' "$1"
}
bad() {
  fail=$((fail + 1))
  printf 'FAIL %s\n' "$1" >&2
}
check() { # check <name> <expected-exit> <expect-substring> <actual-exit> <output>
  if [ "$4" = "$2" ] && { [ -z "$3" ] || printf '%s' "$5" | grep -qF "$3"; }; then
    ok "$1"
  else
    bad "$1 (exit=$4 want=$2; output: $(printf '%s' "$5" | head -3 | tr '\n' ' '))"
  fi
}

# Shim make/nix so gated paths terminate instantly and record that they ran.
mkdir -p "$WORK/bin"
cat >"$WORK/bin/make" <<'EOF'
#!/bin/sh
echo "SHIM-MAKE $*"
exit "${SHIM_MAKE_EXIT:-0}"
EOF
cat >"$WORK/bin/nix" <<'EOF'
#!/bin/sh
echo "SHIM-NIX $*"
exit "${SHIM_NIX_EXIT:-0}"
EOF
cat >"$WORK/bin/uv" <<'EOF'
#!/bin/sh
exit 0
EOF
cat >"$WORK/bin/gitleaks" <<'EOF'
#!/bin/sh
echo "SHIM-GITLEAKS $*"
exit "${SHIM_GITLEAKS_EXIT:-0}"
EOF
chmod +x "$WORK/bin/make" "$WORK/bin/nix" "$WORK/bin/uv" "$WORK/bin/gitleaks"
# The real scanner, when installed, backs the end-to-end leak scenarios; the
# shim shadows it everywhere else.
REAL_GITLEAKS=$(command -v gitleaks || true)
export PATH="$WORK/bin:$PATH"

new_repo() { # new_repo <dir> — fresh repo carrying the gate files
  rm -rf "$1"
  mkdir -p "$1"
  git -C "$1" init -q
  mkdir -p "$1/.githooks"
  cp "$REPO_ROOT/.githooks/pre-push" "$1/.githooks/pre-push"
  cp "$REPO_ROOT/.githooks/install" "$1/.githooks/install"
  chmod +x "$1/.githooks/pre-push" "$1/.githooks/install"
  touch "$1/flake.nix"
  git -C "$1" add -A
  git -C "$1" commit -qm init
}

# ---------- hook scenarios ----------
new_repo "$WORK/hook"
cd "$WORK/hook"
HEAD_SHA=$(git rev-parse HEAD)
git commit -qm second --allow-empty
HEAD2=$(git rev-parse HEAD)

out=$(SCRIBE_SKIP_PREPUSH=1 ./.githooks/pre-push </dev/null 2>&1) && rc=0 || rc=$?
check "hook: skip var" 0 "skipped" "$rc" "$out"
out=$(SCRIBE_SKIP_PREPUSH=0 ./.githooks/pre-push </dev/null 2>&1) && rc=0 || rc=$?
check "hook: skip var =0 does NOT skip" 0 "running the full gate" "$rc" "$out"
out=$(printf 'refs/heads/x %s refs/heads/x %s\n' "$Z40" "$HEAD_SHA" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: sha1 deletion skips" 0 "only ref deletions" "$rc" "$out"
out=$(printf 'refs/heads/x %s refs/heads/x %s\n' "$Z64" "$HEAD_SHA" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: sha256 deletion skips" 0 "only ref deletions" "$rc" "$out"
out=$(printf 'refs/heads/x %s refs/heads/x %s' "$Z40" "$HEAD_SHA" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: no-trailing-newline deletion skips" 0 "only ref deletions" "$rc" "$out"
out=$(printf 'refs/tags/v1 %s refs/tags/v1 %s\n' "$HEAD2" "$Z40" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: tag push runs both gates" 0 "SHIM-NIX flake check" "$rc" "$out"
out=$(printf 'refs/heads/b %s refs/heads/b %s\n' "$HEAD_SHA" "$Z40" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: non-HEAD push warns" 0 "not HEAD" "$rc" "$out"
out=$(./.githooks/pre-push </dev/null 2>&1) && rc=0 || rc=$?
check "hook: EOF manual invocation runs gate" 0 "SHIM-MAKE check" "$rc" "$out"
out=$(printf 'refs/heads/x %s refs/heads/x %s\nrefs/heads/y %s refs/heads/y %s\n' "$Z40" "$HEAD_SHA" "$HEAD2" "$Z40" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: mixed delete+code runs gate" 0 "SHIM-MAKE check" "$rc" "$out"
echo dirty >>flake.nix
out=$(printf 'refs/heads/m %s refs/heads/m %s\n' "$HEAD2" "$Z40" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: dirty tree NOTE" 0 "working tree is dirty" "$rc" "$out"
git checkout -q flake.nix
touch untracked.txt
out=$(printf 'refs/heads/m %s refs/heads/m %s\n' "$HEAD2" "$Z40" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: untracked NOTE" 0 "untracked files exist" "$rc" "$out"
rm untracked.txt
out=$(printf 'refs/heads/m %s refs/heads/m %s\n' "$HEAD2" "$Z40" | SHIM_MAKE_EXIT=130 ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: make failure preserves status + bypass hint" 130 "make check FAILED" "$rc" "$out"
out=$(printf 'refs/heads/m %s refs/heads/m %s\n' "$HEAD2" "$Z40" | SHIM_NIX_EXIT=143 ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "hook: nix failure preserves status + bypass hint" 143 "nix flake check FAILED" "$rc" "$out"
rm flake.nix && git add -A && git commit -qm noflake
H3=$(git rev-parse HEAD)
out=$(printf 'refs/heads/m %s refs/heads/m %s\n' "$H3" "$Z40" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
if printf '%s' "$out" | grep -q "SHIM-NIX"; then
  bad "hook: no flake.nix skips nix gate"
else
  check "hook: no flake.nix skips nix gate" 0 "SHIM-MAKE check" "$rc" "$out"
fi

# ---------- leak-scan scenarios ----------
new_repo "$WORK/leak"
cd "$WORK/leak"
LBASE=$(git rev-parse HEAD)
# A remote-tracking ref marks what the remote already has.
ORIGIN_URL=https://example.invalid/scribe.git
git remote add origin "$ORIGIN_URL"
git update-ref refs/remotes/origin/main "$LBASE"
push_ref() { # push_ref <local-sha> <remote-sha> — one stdin record for the hook
  printf 'refs/heads/main %s refs/heads/main %s\n' "$1" "$2"
}
TERMS="$WORK/private-terms"
printf '# fleet names\n\n  \nsecrethost-7\nAcme Widgets\n' >"$TERMS"

echo clean >clean.txt && git add clean.txt && git commit -qm clean
LCLEAN=$(git rev-parse HEAD)
out=$(push_ref "$LCLEAN" "$LBASE" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: gitleaks scans the pushed range" 0 "SHIM-GITLEAKS git --log-opts=--root --diff-merges=separate --text --no-textconv --no-ext-diff $LBASE..$LCLEAN" "$rc" "$out"
check "leak: missing term list warns once" 0 "private-term list not found" "$rc" "$out"
if [ "$(printf '%s' "$out" | grep -c "private-term list not found")" = 1 ]; then
  ok "leak: missing term list warns exactly once"
else
  bad "leak: missing term list warns exactly once"
fi
out=$(push_ref "$LCLEAN" "$LBASE" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: clean range with term list passes" 0 "SHIM-MAKE check" "$rc" "$out"
if printf '%s' "$out" | grep -q "private-term list not found"; then
  bad "leak: present term list does not warn"
else
  ok "leak: present term list does not warn"
fi

out=$(push_ref "$LCLEAN" "$LBASE" | SHIM_GITLEAKS_EXIT=1 ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: gitleaks finding refuses" 1 "gitleaks found" "$rc" "$out"
if printf '%s' "$out" | grep -q "SHIM-MAKE"; then
  bad "leak: gitleaks finding stops before make"
else
  ok "leak: gitleaks finding stops before make"
fi

out=$(push_ref "$LCLEAN" "$Z40" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: new ref scans commits on no remote" 0 "SHIM-GITLEAKS git --log-opts=--root --diff-merges=separate --text --no-textconv --no-ext-diff $LCLEAN --not --remotes=origin" "$rc" "$out"
out=$(push_ref "$LCLEAN" "1234567890123456789012345678901234567890" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: unknown remote sha scans commits on no remote" 0 "SHIM-GITLEAKS git --log-opts=--root --diff-merges=separate --text --no-textconv --no-ext-diff $LCLEAN --not --remotes=origin" "$rc" "$out"
out=$(./.githooks/pre-push </dev/null 2>&1) && rc=0 || rc=$?
check "leak: manual run scans HEAD's unpushed commits" 0 "SHIM-GITLEAKS git --log-opts=--root --diff-merges=separate --text --no-textconv --no-ext-diff HEAD --not --remotes=origin" "$rc" "$out"

echo "deploy to SECRETHOST-7 tonight" >term.txt && git add term.txt && git commit -qm term
LTERM=$(git rev-parse HEAD)
out=$(push_ref "$LTERM" "$LBASE" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: listed term in an added line refuses (any case)" 1 "private term" "$rc" "$out"
if printf '%s' "$out" | grep -q "SHIM-MAKE"; then
  bad "leak: term hit stops before make"
else
  ok "leak: term hit stops before make"
fi
mkdir -p "$HOME/.config/scribe"
cp "$TERMS" "$HOME/.config/scribe/private-terms"
out=$(push_ref "$LTERM" "$LBASE" | ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: default term list path is read" 1 "private term" "$rc" "$out"
rm "$HOME/.config/scribe/private-terms"
out=$(push_ref "$LTERM" "$LTERM" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term already on the remote is not rescanned" 0 "SHIM-MAKE check" "$rc" "$out"

git rm -q term.txt && git commit -qm "drop the note"
LDROP=$(git rev-parse HEAD)
out=$(push_ref "$LDROP" "$LTERM" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term on a removed line passes" 0 "SHIM-MAKE check" "$rc" "$out"

git commit -q --allow-empty -m "notes from Acme Widgets call"
LMSG=$(git rev-parse HEAD)
out=$(push_ref "$LMSG" "$LDROP" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: listed term in a commit message refuses" 1 "private term" "$rc" "$out"
git commit -q --allow-empty -m "summary" -m "- follow up with acme widgets"
LBUL=$(git rev-parse HEAD)
out=$(push_ref "$LBUL" "$LMSG" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: listed term on a message line starting with - refuses" 1 "private term" "$rc" "$out"

# A term already pushed sits beside the new edit: context lines do not count.
git checkout -q -b ctxcase "$LDROP"
printf 'a\nsecrethost-7 runs it\nb\n' >ctx.txt && git add ctx.txt && git commit -qm ctx
LCTX0=$(git rev-parse HEAD)
printf 'a\nsecrethost-7 runs it\nc\n' >ctx.txt && git commit -qam "edit beside"
LCTX1=$(git rev-parse HEAD)
out=$(push_ref "$LCTX1" "$LCTX0" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term on an unchanged context line passes" 0 "SHIM-MAKE check" "$rc" "$out"
out=$(push_ref "$LCLEAN" "$LBASE" | SCRIBE_PRIVATE_TERMS="$WORK/no-such-file" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term list override path absent warns" 0 "private-term list not found at $WORK/no-such-file" "$rc" "$out"
# A grep that fails (exit 2: a read or write error) must refuse the push, not
# leave the scan with a partial extract.
mkdir -p "$WORK/failgrep"
cat >"$WORK/failgrep/grep" <<EOF
#!/bin/sh
case "\$*" in "\$FAIL_GREP_ON"*) exit 2 ;; esac
exec $(command -v grep) "\$@"
EOF
chmod +x "$WORK/failgrep/grep"
out=$(push_ref "$LCLEAN" "$LBASE" | PATH="$WORK/failgrep:$PATH" FAIL_GREP_ON="-a -e ^+" SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: a failed added-line extract refuses" 1 "could not read the pushed commits" "$rc" "$out"
out=$(push_ref "$LCLEAN" "$LBASE" | PATH="$WORK/failgrep:$PATH" FAIL_GREP_ON="-v -e" SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: a failed term-list read refuses" 1 "cannot read the private-term list" "$rc" "$out"
# A term the merge itself adds (an evil merge) is scanned; one only a parent
# carries is that parent's to answer for.
git checkout -q -b mergecase "$LDROP"
echo side >side.txt && git add side.txt && git commit -qm side
LSIDE=$(git rev-parse HEAD)
git checkout -q -b mergebase "$LDROP"
echo other >other.txt && git add other.txt && git commit -qm other
git merge -q --no-commit "$LSIDE" >/dev/null
echo "secrethost-7" >>side.txt && git add side.txt && git commit -qm "merge side"
LMERGE=$(git rev-parse HEAD)
out=$(push_ref "$LMERGE" "$LDROP" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: listed term added by a merge refuses" 1 "private term" "$rc" "$out"
git checkout -q main

git checkout -q -b pathcase "$LDROP"
mkdir -p secrethost-7 && echo x >secrethost-7/readme && git add -A && git commit -qm "add dir"
LPATH=$(git rev-parse HEAD)
out=$(push_ref "$LPATH" "$LDROP" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: listed term in a file path refuses" 1 "private term" "$rc" "$out"
git checkout -q main

git checkout -q -b emptycase "$LDROP"
mkdir -p secrethost-7 && : >secrethost-7/empty && git add -A && git commit -qm "add empty"
LEMPTY=$(git rev-parse HEAD)
out=$(push_ref "$LEMPTY" "$LDROP" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: listed term in an empty file's path refuses" 1 "private term" "$rc" "$out"
git rm -q -r secrethost-7 && git commit -qm "drop empty"
LRMEMPTY=$(git rev-parse HEAD)
out=$(push_ref "$LRMEMPTY" "$LEMPTY" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: deleting a term-named file passes" 0 "SHIM-MAKE check" "$rc" "$out"
git checkout -q main

# Every pushed commit is scanned, not just the tip, on each push shape.
git checkout -q -b deepcase "$LBASE"
echo "on secrethost-7" >deep.txt && git add deep.txt && git commit -qm deep
echo fine >deep.txt && git commit -qam "tip is clean"
LDEEP=$(git rev-parse HEAD)
out=$(push_ref "$LDEEP" "$LBASE" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term in a non-tip commit refuses" 1 "private term" "$rc" "$out"
out=$(push_ref "$LDEEP" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term in a new branch's commits refuses" 1 "private term" "$rc" "$out"
out=$(push_ref "$LDEEP" "$LCLEAN" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term in a force push's new commits refuses" 1 "private term" "$rc" "$out"
# Once a remote-tracking ref holds the term commit, a new branch on top of
# it sends only its own clean commit.
git update-ref refs/remotes/origin/deep "$LDEEP"
git commit -q --allow-empty -m "clean follow-up"
LDEEP2=$(git rev-parse HEAD)
out=$(push_ref "$LDEEP2" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: new branch skips commits a remote already holds" 0 "SHIM-MAKE check" "$rc" "$out"
git update-ref -d refs/remotes/origin/deep
git checkout -q main

git tag -a v9 -m "release for secrethost-7" "$LCLEAN"
LTAG=$(git rev-parse v9)
out=$(printf 'refs/tags/v9 %s refs/tags/v9 %s\n' "$LTAG" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term in an annotated tag message refuses" 1 "private term" "$rc" "$out"
git tag -d v9 >/dev/null

# A term list that cannot be read as a list refuses; one with no terms warns.
mkdir -p "$WORK/terms-dir"
out=$(push_ref "$LCLEAN" "$LBASE" | SCRIBE_PRIVATE_TERMS="$WORK/terms-dir" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: unreadable term list refuses" 1 "private-term list" "$rc" "$out"
printf '# nothing yet\n\n' >"$WORK/terms-empty"
out=$(push_ref "$LCLEAN" "$LBASE" | SCRIBE_PRIVATE_TERMS="$WORK/terms-empty" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term list with no terms warns" 0 "holds no terms" "$rc" "$out"
printf 'secrethost-7\r\n' >"$WORK/terms-crlf"
out=$(push_ref "$LTERM" "$LBASE" | SCRIBE_PRIVATE_TERMS="$WORK/terms-crlf" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: CRLF term list still matches" 1 "private term" "$rc" "$out"

# A root commit's patch is scanned whatever log.showRoot says.
new_repo "$WORK/leakroot"
cd "$WORK/leakroot"
echo "secrethost-7" >root.txt && git add root.txt && git commit -q --amend -m init
git config log.showRoot false
out=$(push_ref "$(git rev-parse HEAD)" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term in a root commit refuses with log.showRoot off" 1 "private term" "$rc" "$out"
cd "$WORK/leak"

# Only the destination remote's tracking refs mark commits as already sent:
# a commit fetched from another remote still goes out with this push.
git checkout -q -b privcase "$LBASE"
echo "on secrethost-7" >priv.txt && git add priv.txt && git commit -qm priv
git update-ref refs/remotes/private/topic "$(git rev-parse HEAD)"
git commit -q --allow-empty -m "clean on top"
LPRIV=$(git rev-parse HEAD)
out=$(push_ref "$LPRIV" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push origin https://example.invalid/r.git 2>&1) && rc=0 || rc=$?
check "leak: commits another remote holds are still scanned" 1 "private term" "$rc" "$out"
git update-ref -d refs/remotes/private/topic
git checkout -q main

# Added text the patch could disguise: a line starting with "++ ", a line in
# a legacy encoding, a file a local attribute marks -diff.
git checkout -q -b textcase "$LDROP"
printf '++ secrethost-7\n' >plus.txt && git add plus.txt && git commit -qm plus
out=$(push_ref "$(git rev-parse HEAD)" "$LDROP" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term on an added line starting with ++ refuses" 1 "private term" "$rc" "$out"
git checkout -q -b latincase "$LDROP"
printf 'caf\351 on secrethost-7\n' >latin.txt && git add latin.txt && git commit -qm latin
out=$(push_ref "$(git rev-parse HEAD)" "$LDROP" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term on a non-UTF-8 added line refuses" 1 "private term" "$rc" "$out"
git checkout -q -b attrcase "$LDROP"
echo '*.md -diff' >.git/info/attributes
echo "secrethost-7 notes" >notes.md && git add notes.md && git commit -qm notes
out=$(push_ref "$(git rev-parse HEAD)" "$LDROP" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term in a file a local attribute marks -diff refuses" 1 "private term" "$rc" "$out"
rm .git/info/attributes
git checkout -q main

# A tag on a blob or tree sends that object with no commit around it.
LBLOB=$(echo "secrethost-7" | git hash-object -w --stdin)
git tag -a vblob -m blob "$LBLOB"
out=$(printf 'refs/tags/vblob %s refs/tags/vblob %s\n' "$(git rev-parse vblob)" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: a tag on a blob refuses" 1 "points at a blob" "$rc" "$out"
git tag -d vblob >/dev/null

out=$(printf 'refs/heads/secrethost-7 %s refs/heads/secrethost-7 %s\n' "$LCLEAN" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: listed term in a pushed ref name refuses" 1 "private term" "$rc" "$out"

# Only the destination itself says what it holds: tracking refs can describe
# another URL (a pushurl, pushInsteadOf, a URL, origin after set-url).
git checkout -q -b urlcase "$LBASE"
echo "on secrethost-7" >url.txt && git add url.txt && git commit -qm url
LURLTERM=$(git rev-parse HEAD)
git update-ref refs/remotes/origin/topic "$LURLTERM"
git commit -q --allow-empty -m "clean on top"
LURL=$(git rev-parse HEAD)
git init -q --bare "$WORK/holds.git"
git push -q --no-verify "$WORK/holds.git" "$LURLTERM:refs/heads/topic"
git init -q --bare "$WORK/empty.git"
out=$(push_ref "$LURL" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push origin "$WORK/holds.git" 2>&1) && rc=0 || rc=$?
check "leak: a push skips what the destination already holds" 0 "SHIM-MAKE check" "$rc" "$out"
out=$(push_ref "$LURL" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push origin https://example.invalid/public.git 2>&1) && rc=0 || rc=$?
check "leak: a destination that cannot be read gets the whole history scanned" 1 "private term" "$rc" "$out"
git remote set-url origin "$WORK/empty.git"
out=$(push_ref "$LURL" "$Z40" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push origin "$WORK/empty.git" 2>&1) && rc=0 || rc=$?
check "leak: after set-url, tracking refs do not hide what the destination lacks" 1 "private term" "$rc" "$out"
git remote set-url origin "$ORIGIN_URL"
git update-ref -d refs/remotes/origin/topic
git checkout -q main

# A path is matched as git stores it, not as git quotes it for display.
QTERMS="$WORK/private-terms-quoted"
printf '%s\n' 'Jane "Jay" Doe' >"$QTERMS"
git checkout -q -b quotecase "$LBASE"
: >'Jane "Jay" Doe.txt' && git add -A && git commit -qm quote
out=$(push_ref "$(git rev-parse HEAD)" "$LBASE" | SCRIBE_PRIVATE_TERMS="$QTERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: term in a path git would quote refuses" 1 "private term" "$rc" "$out"
git checkout -q main

# A scratch file the term check cannot read must refuse, not count as clean.
mkdir -p "$WORK/failcat"
cat >"$WORK/failcat/cat" <<EOF
#!/bin/sh
case "\$*" in */added*) exit 1 ;; esac
exec $(command -v cat) "\$@"
EOF
chmod +x "$WORK/failcat/cat"
out=$(push_ref "$LTERM" "$LBASE" | PATH="$WORK/failcat:$PATH" SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: an unreadable added-line extract does not pass the term check" 1 "private term" "$rc" "$out"

# Case folds beyond ASCII whatever locale the push runs in.
ACUTE_LOWER=$(printf 'jos\303\251')
ACUTE_UPPER=$(printf 'JOS\303\211')
utf8_found=""
for loc in C.UTF-8 en_US.UTF-8; do
  if printf '%s\n' "$ACUTE_UPPER" | LC_ALL=$loc grep -qiF "$ACUTE_LOWER" 2>/dev/null; then utf8_found=1; fi
done
if [ -n "$utf8_found" ]; then
  ATERMS="$WORK/private-terms-accent"
  printf '%s\n' "$ACUTE_LOWER" >"$ATERMS"
  git checkout -q -b accentcase "$LBASE"
  printf 'met %s\n' "$ACUTE_UPPER" >acute.txt && git add acute.txt && git commit -qm acute
  out=$(push_ref "$(git rev-parse HEAD)" "$LBASE" | LC_ALL=C SCRIBE_PRIVATE_TERMS="$ATERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: an accented term in another case refuses under LC_ALL=C" 1 "private term" "$rc" "$out"
  git checkout -q main
else
  ok "leak: accented case fold (no UTF-8 locale on this machine; not run)"
fi
out=$(push_ref "$LCLEAN" "$Z40" | ./.githooks/pre-push "$WORK/a mirror/r.git" "$WORK/a mirror/r.git" 2>&1) && rc=0 || rc=$?
check "leak: a push to a path with spaces is scanned" 0 "SHIM-MAKE check" "$rc" "$out"

# A replacement ref must not stand in for the commit the push sends.
git checkout -q -b replcase "$LDROP"
echo "on secrethost-7" >repl.txt && git add repl.txt && git commit -qm repl
LREPL=$(git rev-parse HEAD)
LSHOW=$(git commit-tree "$LDROP^{tree}" -p "$LDROP" -m clean)
git replace "$LREPL" "$LSHOW"
out=$(push_ref "$LREPL" "$LDROP" | SCRIBE_PRIVATE_TERMS="$TERMS" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: a replacement ref does not hide the pushed commit" 1 "private term" "$rc" "$out"
git replace -d "$LREPL" >/dev/null
git checkout -q main

# gitleaks absent: PATH without any directory that holds a gitleaks binary,
# keeping the shims and whatever the hook needs from those directories.
mkdir -p "$WORK/bin-nogl"
ln -sf "$WORK/bin/make" "$WORK/bin/nix" "$WORK/bin/uv" "$WORK/bin-nogl/"
nogl_path="$WORK/bin-nogl"
IFS=: read -r -a path_dirs <<<"$PATH"
for d in "${path_dirs[@]}"; do
  [ -n "$d" ] && [ "$d" != "$WORK/bin" ] && [ ! -x "$d/gitleaks" ] && nogl_path="$nogl_path:$d"
done
for t in git bash sh cat grep sed mktemp rm head tr env; do
  if ! PATH="$nogl_path" command -v "$t" >/dev/null 2>&1; then
    ln -sf "$(command -v "$t")" "$WORK/bin-nogl/$t"
  fi
done
out=$(push_ref "$LCLEAN" "$LBASE" | PATH="$nogl_path" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
check "leak: missing gitleaks refuses" 1 "gitleaks not on PATH" "$rc" "$out"

# End to end with the real scanner: a fake token is refused, a clean range is not.
if [ -n "$REAL_GITLEAKS" ]; then
  mkdir -p "$WORK/bin-realgl"
  ln -sf "$REAL_GITLEAKS" "$WORK/bin-realgl/gitleaks"
  git checkout -q -b tokcase "$LCLEAN"
  # Assembled at run time so this file itself holds no token-shaped string.
  FAKE_TOKEN=$(printf '%s%s' "ghp_" "aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gI3kM5")
  printf 'token = "%s"\n' "$FAKE_TOKEN" >tok.txt
  git add tok.txt && git commit -qm tok
  LTOK=$(git rev-parse HEAD)
  out=$(push_ref "$LTOK" "$LCLEAN" | PATH="$WORK/bin-realgl:$PATH" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: real gitleaks refuses a fake token" 1 "gitleaks found" "$rc" "$out"
  out=$(push_ref "$LCLEAN" "$LBASE" | PATH="$WORK/bin-realgl:$PATH" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: real gitleaks passes a clean range" 0 "SHIM-MAKE check" "$rc" "$out"
  git checkout -q -b tokmsg "$LCLEAN"
  git commit -q --allow-empty -m "use token ${FAKE_TOKEN}"
  out=$(push_ref "$(git rev-parse HEAD)" "$LCLEAN" | PATH="$WORK/bin-realgl:$PATH" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: real gitleaks refuses a token in a commit message" 1 "gitleaks found" "$rc" "$out"
  git tag -a v10 -m "token ${FAKE_TOKEN}" "$LCLEAN"
  out=$(printf 'refs/tags/v10 %s refs/tags/v10 %s\n' "$(git rev-parse v10)" "$Z40" | PATH="$WORK/bin-realgl:$PATH" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: real gitleaks refuses a token in a tag message" 1 "gitleaks found" "$rc" "$out"
  git tag -d v10 >/dev/null
  git checkout -q -b tokside "$LCLEAN"
  echo s >s.txt && git add s.txt && git commit -qm s
  LTSIDE=$(git rev-parse HEAD)
  git checkout -q -b tokmerge "$LCLEAN"
  echo o >o.txt && git add o.txt && git commit -qm o
  git merge -q --no-commit "$LTSIDE" >/dev/null
  printf 'k = "%s"\n' "$FAKE_TOKEN" >>s.txt && git add s.txt && git commit -qm "merge s"
  out=$(push_ref "$(git rev-parse HEAD)" "$LCLEAN" | PATH="$WORK/bin-realgl:$PATH" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: real gitleaks refuses a token a merge adds" 1 "gitleaks found" "$rc" "$out"
  git checkout -q -b tokattr "$LCLEAN"
  echo '*.md -diff' >.git/info/attributes
  printf 'k = "%s"\n' "$FAKE_TOKEN" >tok.md && git add tok.md && git commit -qm tokmd
  out=$(push_ref "$(git rev-parse HEAD)" "$LCLEAN" | PATH="$WORK/bin-realgl:$PATH" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: real gitleaks refuses a token in a file marked -diff" 1 "gitleaks found" "$rc" "$out"
  rm .git/info/attributes
  git checkout -q -b tokconv "$LCLEAN"
  echo '*.txt diff=redact' >.git/info/attributes
  git config diff.redact.textconv "sed s/ghp_/REDACTED_/"
  printf 'k = "%s"\n' "$FAKE_TOKEN" >conv.txt && git add conv.txt && git commit -qm conv
  out=$(push_ref "$(git rev-parse HEAD)" "$LCLEAN" | PATH="$WORK/bin-realgl:$PATH" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: real gitleaks refuses a token a textconv would rewrite" 1 "gitleaks found" "$rc" "$out"
  rm .git/info/attributes
  git config --unset diff.redact.textconv
  git checkout -q tokmerge
  git config log.diffMerges off
  out=$(push_ref "$(git rev-parse HEAD)" "$LCLEAN" | PATH="$WORK/bin-realgl:$PATH" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: real gitleaks refuses a merge token with log.diffMerges off" 1 "gitleaks found" "$rc" "$out"
  git config --unset log.diffMerges
  git checkout -q main
  # git -c on the push reaches gitleaks' own git log through the environment.
  root_blob=$(printf 'token = "%s"\n' "$FAKE_TOKEN" | git hash-object -w --stdin)
  LROOT=$(git commit-tree "$(printf '100644 blob %s\troot.txt\n' "$root_blob" | git mktree)" -m root)
  out=$(printf 'refs/heads/rootcase %s refs/heads/rootcase %s\n' "$LROOT" "$Z40" | GIT_CONFIG_PARAMETERS="'log.showroot=false'" PATH="$WORK/bin-realgl:$PATH" ./.githooks/pre-push 2>&1) && rc=0 || rc=$?
  check "leak: real gitleaks refuses a root-commit token with log.showRoot off" 1 "gitleaks found" "$rc" "$out"
  git checkout -q main
else
  echo "note: gitleaks not installed — real-scanner scenarios not run" >&2
fi

# ---------- installer scenarios ----------
ins() { sh ./.githooks/install "$@" 2>&1; }
hp() { git config --local --get core.hooksPath || true; }

new_repo "$WORK/i1" && cd "$WORK/i1"
out=$(ins) && rc=0 || rc=$?
check "install: fresh spawn arms" 0 "armed" "$rc" "$out"
if [ "$(hp)" = ".githooks" ]; then ok "install: hooksPath written"; else bad "install: hooksPath written"; fi
out=$(ins)
check "install: idempotent re-entry" 0 "armed" 0 "$out"

new_repo "$WORK/i2" && cd "$WORK/i2/.githooks" # SUBDIRECTORY entry — the round-3 bug
out=$(sh ./install 2>&1) && rc=0 || rc=$?
check "install: arms from a subdirectory" 0 "armed" "$rc" "$out"

new_repo "$WORK/i3" && cd "$WORK/i3"
printf '#!/bin/sh\n' >.git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
out=$(ins) && rc=0 || rc=$?
check "install: existing hook refuses" 0 "would be disabled" "$rc" "$out"
if [ -z "$(hp)" ]; then ok "install: refusal wrote nothing"; else bad "install: refusal wrote nothing"; fi

new_repo "$WORK/i4" && cd "$WORK/i4"
git config --local core.hooksPath .husky
out=$(ins) && rc=0 || rc=$?
check "install: local hooksPath refuses" 0 "already '.husky'" "$rc" "$out"

new_repo "$WORK/i5" && cd "$WORK/i5"
git config --global core.hooksPath "$WORK/ghooks"
out=$(ins) && rc=0 || rc=$?
git config --global --unset core.hooksPath
check "install: GLOBAL hooksPath refuses" 0 "already" "$rc" "$out"

new_repo "$WORK/i6" && cd "$WORK/i6"
mkdir .git/hooks/adir # a directory is not a hook
out=$(ins) && rc=0 || rc=$?
check "install: directory in hooks dir still arms" 0 "armed" "$rc" "$out"

new_repo "$WORK/i7" && cd "$WORK/i7"
rm -rf .git/hooks # missing hooks dir = no hooks = safe
out=$(ins) && rc=0 || rc=$?
check "install: missing hooks dir arms" 0 "armed" "$rc" "$out"

new_repo "$WORK/i8" && cd "$WORK/i8"
chmod 555 .git
out=$(ins) && rc=0 || rc=$?
chmod 755 .git
check "install: unwritable config refuses loudly" 0 "write failed" "$rc" "$out"

rm -rf "$WORK/i9" && mkdir -p "$WORK/i9" && cd "$WORK/i9" # foreign repo: no marker
git init -q && git commit -qm init --allow-empty
# invoke the flake's own copy, as `nix develop <url>` from a foreign repo would
out=$(sh "$REPO_ROOT/.githooks/install" 2>&1) && rc=0 || rc=$?
check "install: foreign repo (no marker) silent" 0 "" "$rc" "$out"
if [ -z "$out" ]; then ok "install: foreign repo no output"; else bad "install: foreign repo no output ($out)"; fi

new_repo "$WORK/i10" && cd "$WORK/i10" # flake-identity mismatch
printf '#!/bin/sh\nexit 0\n' >"$WORK/other-hook"
out=$(ins "$WORK/other-hook") && rc=0 || rc=$?
check "install: flake-identity mismatch refuses" 0 "not the one this dev shell ships" "$rc" "$out"
if [ -z "$(hp)" ]; then ok "install: mismatch wrote nothing"; else bad "install: mismatch wrote nothing"; fi

new_repo "$WORK/i11" && cd "$WORK/i11" # flake-identity match arms
out=$(ins "$WORK/i11/.githooks/pre-push") && rc=0 || rc=$?
check "install: flake-identity match arms" 0 "armed" "$rc" "$out"

new_repo "$WORK/i12" # untracked marker: overwrite with untracked content
cd "$WORK/i12"
git rm -q --cached .githooks/pre-push && git commit -qm untrack
out=$(ins) && rc=0 || rc=$?
check "install: untracked marker silent" 0 "" "$rc" "$out"

new_repo "$WORK/i13" && cd "$WORK/i13" # worktree note
git worktree add -q ../i13-wt -b other
out=$(ins) && rc=0 || rc=$?
check "install: multi-worktree caution" 0 "worktrees share this hook config" "$rc" "$out"

printf '\n%d passed, %d failed\n' "$pass" "$fail"
[ "$fail" -eq 0 ]
