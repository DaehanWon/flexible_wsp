#!/bin/bash
# build the v9nLns run tree locally: main's 1.0 (tools, configs, prereg, ops; no tools/branches) at REF,
# then the 1.1-v9nL overlay, then the 1.1-v9nLns overlay (both from REF; WORKTREE = HEAD + the working-tree v9nLns overlay)
set -euo pipefail
REPO=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP
REF=$1
OUT=$2
SCR=$(dirname "$OUT")
rm -rf "$OUT"
mkdir -p "$OUT"
cd "$REPO"
base=$REF
[ "$REF" = WORKTREE ] && base=HEAD
git archive "$base" 1.0/tools 1.0/configs 1.0/prereg 1.0/ops | tar -x -C "$OUT"
rm -rf "$OUT/1.0/tools/branches"
T=$(mktemp -d "$SCR/ovl.XXXX")
for b in 1.1-v9nL 1.1-v9nLns; do
  if [ "$REF" = WORKTREE ] && [ "$b" = 1.1-v9nLns ]; then
    cp -R "1.0/tools/branches/$b/1.0/." "$OUT/1.0/"
  else
    git archive "$base" "1.0/tools/branches/$b" | tar -x -C "$T"
    cp -R "$T/1.0/tools/branches/$b/1.0/." "$OUT/1.0/"
  fi
done
rm -rf "$T"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
find "$OUT" -name .DS_Store -delete
echo "staged $REF -> $OUT: $(find "$OUT" -type f | wc -l) files"
