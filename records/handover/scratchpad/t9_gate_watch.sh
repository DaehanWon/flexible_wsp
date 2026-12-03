#!/bin/bash
# Opens rsuite_t9_ok once all ten 1.1_RS_v9_* runs are state ok (teacher lines read their instructions from those runs).
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
for i in $(seq 60); do
  n=$(scripts/cs103.sh run 'cd 1.0/runs && c=0; for r in 1.1_RS_v9_ocr 1.1_RS_v9_tp 1.1_RS_v9_drl 1.1_RS_v9_fu 1.1_RS_v9_iec 1.1_RS_v9_ikw 1.1_RS_v9_inc 1.1_RS_v9_iqt 1.1_RS_v9_ide 1.1_RS_v9_itl; do s=$(python3 -c "import json;print(json.load(open(\"$r/status.json\")).get(\"state\"))" 2>/dev/null); [ "$s" = ok ] && c=$((c+1)); done; echo OKN $c' 2>/dev/null | grep '^OKN' | awk '{print $2}')
  if [ "$n" = 10 ]; then
    touch 1.0/ops/m13/flags/rsuite_t9_ok
    git add 1.0/ops/m13/flags/rsuite_t9_ok && git commit -q -m "1.1 range suite wave 1: all ten runs of ours finished, teacher reference gate opened

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git pull -q --rebase --autostash origin main && git push -q origin main
    echo "$(TZ=Asia/Seoul date '+%H:%M:%S') all 10 ok: rsuite_t9_ok opened"; exit 0
  fi
  sleep 120
done
echo "$(TZ=Asia/Seoul date '+%H:%M:%S') gave up after 2 h: $n of 10 ok"
