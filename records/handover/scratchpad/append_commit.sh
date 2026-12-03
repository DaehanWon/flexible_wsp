#!/bin/bash
# usage: append_commit.sh "<commit message>" <repo-file> <lines-file> [<repo-file> <lines-file> ...]
# Appends each lines-file to the end of its repo file, in the working tree AND in the index (index = HEAD version + my
# lines only, so other sessions' uncommitted edits in the same file are not committed), then
# commit -> pull --rebase --autostash -> push -> fetch -> HEAD == origin/main, in one go.
set -eu
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP
MSG=$1; shift
[ -z "$(git diff --cached --name-only)" ] || { echo "index not empty (another session staged files): not committing"; git diff --cached --name-only; exit 3; }
T=$(mktemp -d "${TMPDIR:-/tmp}/appcommit.XXXXXX")
files=()
while [ $# -ge 2 ]; do
  f=$1; add=$2; shift 2
  git show "HEAD:$f" > "$T/head"
  # working tree: append (with a newline first if the file does not end with one)
  [ -n "$(tail -c1 "$f")" ] && printf '\n' >> "$f"
  cat "$add" >> "$f"
  # index: HEAD version + my lines
  [ -n "$(tail -c1 "$T/head")" ] && printf '\n' >> "$T/head"
  cat "$add" >> "$T/head"
  blob=$(git hash-object -w "$T/head")
  mode=$(git ls-files -s -- "$f" | awk '{print $1}')
  git update-index --cacheinfo "$mode,$blob,$f"
  files+=("$f")
done
git diff --cached --stat
git commit -q -m "$MSG" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git show --stat --format="%h %s" HEAD | head -8
git log -1 --format=%H | head -1
git pull --rebase --autostash origin main 2>&1 | tail -3
git push origin HEAD:main 2>&1 | tail -2
git fetch origin 2>&1 | tail -1
h=$(git rev-parse HEAD); o=$(git rev-parse origin/main)
echo "HEAD $h"; echo "origin/main $o"
[ "$h" = "$o" ] && echo "PUSH VERIFIED" || echo "PUSH NOT VERIFIED"
git status --short -- "${files[@]}"
rm -rf "$T"
