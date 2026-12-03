#!/bin/bash
# stage code/loramerge_<short commit> on cs103: main commit's 1.0/{tools,configs,prereg}, then the overlays
# 1.1-mergescale -> 1.1-lora -> 1.1-loramerge (later wins), ops copied from code/mergescale_04533e6, cost/runs/data symlinks.
set -eu
REPO=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP
SP=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad
cd "$REPO"
C=$(git rev-parse HEAD); SC=$(git rev-parse --short=7 HEAD)
[ "$C" = "$(git rev-parse origin/main)" ] || { echo "HEAD != origin/main"; exit 1; }
ST=$SP/stage_$SC; rm -rf "$ST"; mkdir -p "$ST/tree" "$ST/ov"
git archive "$C" 1.0/tools 1.0/configs 1.0/prereg | tar -x -C "$ST/tree"
for v in 1.1-mergescale 1.1-lora 1.1-loramerge; do
  git archive "$C" "1.1/variants/$v/1.0" | tar -x -C "$ST/ov"
  cp -R "$ST/ov/1.1/variants/$v/1.0/." "$ST/tree/1.0/"
done
find "$ST/tree" -name __pycache__ -prune -o -type f -print | wc -l
COPYFILE_DISABLE=1 tar --no-mac-metadata -czf "$ST/code.tgz" -C "$ST/tree" 1.0
NAME=loramerge_$SC
echo "commit $C name $NAME"
scripts/cs103.sh run "set -e; cd /data/daehan/Flexible_WSP; test ! -e code/$NAME; mkdir -p code/$NAME; tar -xzf - -C code/$NAME; du -sh code/mergescale_04533e6/1.0/ops; cp -a code/mergescale_04533e6/1.0/ops code/$NAME/1.0/ops; ln -s /data/daehan/Flexible_WSP/1.0/cost code/$NAME/1.0/cost; ln -s /data/daehan/Flexible_WSP/1.0/runs code/$NAME/1.0/runs; ln -s /data/daehan/Flexible_WSP/data code/$NAME/data; cd code/$NAME; echo HASH \$(python 1.0/tools/run.py --code-hash)" < "$ST/code.tgz"
