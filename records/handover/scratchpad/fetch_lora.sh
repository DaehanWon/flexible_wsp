#!/bin/bash
# Finished LoRA range-suite sessions that penguin does not have yet:
#   bengio 1.1_MRS_lora_*  and  cs103 1.1_RS_lora2e4_* (itl moved to cs103 at 15:05) and cs103 1.1_RS_lora1e3_* (lr 1e-3, 15:5x)
# source -> Mac 1.0/runs/<run>/sessions/<sid>/ (gitignored) -> penguin same path. sha256 checked source = Mac = penguin.
set -u
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
T=$(mktemp -d "${TMPDIR:-/tmp}/fetchlora.XXXXXX")
remote() { case "$1" in bengio) scripts/mlml.sh bengio run "$2" 2>/dev/null ;; cs103) scripts/cs103.sh run "$2" 2>/dev/null ;; esac; }
glob_of() { case "$1" in bengio) echo '1.1_MRS_lora_*' ;; cs103) echo '1.1_RS_lora2e4_* 1.1_RS_lora1e3_*' ;; esac; }
echo "[fetch] $(TZ=Asia/Seoul date '+%m-%d %H:%M:%S') start"
scripts/penguin.sh run 'cd 1.0/runs && for d in 1.1_MRS_lora_*/sessions/* 1.1_RS_lora2e4_*/sessions/* 1.1_RS_lora1e3_*/sessions/*; do [ -f "$d/result.json" ] && [ -f "$d/edits.npz" ] && echo "S $d"; done' 2>/dev/null \
  | grep '^S ' | cut -c3- | sort > "$T/p.lst"
tot=0; rc=0
for src in bengio cs103; do
  g=$(glob_of $src)
  # finished: result.json and edits.npz both there, result.json older than 90 s
  remote $src "cd 1.0/runs && now=\$(date +%s); for r in $g; do for d in \$r/sessions/*; do [ -f \"\$d/result.json\" ] && [ -f \"\$d/edits.npz\" ] || continue; [ \$((now - \$(stat -c %Y \"\$d/result.json\"))) -gt 90 ] && echo \"S \$d\"; done; done" \
    | grep '^S ' | cut -c3- | sort > "$T/$src.lst"
  comm -23 "$T/$src.lst" "$T/p.lst" > "$T/$src.new"
  nb=$(wc -l < "$T/$src.lst" | tr -d ' '); tot=$((tot + nb))
  echo "[fetch] $src finished $nb, new $(wc -l < "$T/$src.new" | tr -d ' ')"
  [ -s "$T/$src.new" ] || continue
  FILES=$(while read -r d; do printf '%s %s %s ' "$d/edits.npz" "$d/result.json" "$d/transcript.jsonl"; done < "$T/$src.new")
  mkdir -p 1.0/runs
  remote $src "cd 1.0/runs && tar cf - $FILES" | tar xf - -C 1.0/runs || { echo "[fetch] tar from $src FAILED"; rc=2; continue; }
  remote $src "cd 1.0/runs && sha256sum $FILES" | grep -E '^[0-9a-f]{64} ' | sort -k2 > "$T/$src.sha"
  ( cd 1.0/runs && shasum -a 256 $FILES ) | sort -k2 > "$T/$src.m.sha"
  n_files=$(echo $FILES | wc -w | tr -d ' ')
  if [ "$(wc -l < "$T/$src.sha" | tr -d ' ')" != "$n_files" ] || ! diff -q "$T/$src.sha" "$T/$src.m.sha" >/dev/null; then
    echo "[fetch] sha256 $src != Mac"; diff "$T/$src.sha" "$T/$src.m.sha" | head; rc=3; continue
  fi
  echo "[fetch] $src = Mac sha256 for $n_files files"
  for r in $(cut -d/ -f1 "$T/$src.new" | sort -u); do scripts/penguin.sh push "1.0/runs/$r" 2>&1 | tail -1; done
  scripts/penguin.sh run "cd 1.0/runs && sha256sum $FILES" 2>/dev/null | grep -E '^[0-9a-f]{64} ' | sort -k2 > "$T/$src.p.sha"
  if ! diff -q "$T/$src.m.sha" "$T/$src.p.sha" >/dev/null; then
    echo "[fetch] sha256 Mac != penguin"; diff "$T/$src.m.sha" "$T/$src.p.sha" | head; rc=4; continue
  fi
  echo "[fetch] Mac = penguin sha256 for $n_files files; sessions:"
  grep 'edits.npz' "$T/$src.p.sha" | awk '{print "  " substr($1,1,12) "  " $2}'
done
np=$(scripts/penguin.sh run 'cd 1.0/runs && ls 1.1_MRS_lora_*/sessions/*/edits.npz 1.1_RS_lora2e4_*/sessions/*/edits.npz 2>/dev/null | wc -l' 2>/dev/null | tail -1)
n3=$(scripts/penguin.sh run 'cd 1.0/runs && ls 1.1_RS_lora1e3_*/sessions/*/edits.npz 2>/dev/null | wc -l' 2>/dev/null | tail -1)
echo "[fetch] all sources finished $tot (lr 2e-4 and 1e-3); on penguin: lr 2e-4 $np of 38, lr 1e-3 $n3"
[ "$np" = 38 ] && echo "[fetch] lr 2e-4: all 38 on penguin"
echo "[fetch] $(TZ=Asia/Seoul date '+%m-%d %H:%M:%S') done rc $rc"
rm -rf "$T"
exit $rc
