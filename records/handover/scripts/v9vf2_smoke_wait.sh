#!/bin/bash
# Waits (re-checking each minute, at most 60 checks) for a cs103 card with used + 30 GiB <= 78 GiB, then launches the
# v9vf smoke there once and exits. Cards: G1-G5 by UUID only.
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
uuid() { case "$1" in 1) echo GPU-50776127-27b1-9aa1-3419-85b292da4f04;; 2) echo GPU-37da427c-e23c-7d0f-9283-075083ce9ac9;;
  3) echo GPU-a7b392fa-70f7-934d-38c5-898360e57d31;; 4) echo GPU-6c3df329-6760-6320-4613-e6a25973be69;;
  5) echo GPU-446f0d79-347a-62cb-f394-be4a9f8b410e;; *) echo "";; esac; }
C=0e963244fc02b4911ad6894fbe93633cbb62634c
H=38dace36008e72c99cf59dfdd059cb72a260d4f8838492b46c66e8dea15a1af3
LIMIT=49152   # MiB: 78 GiB - 30 GiB = 48 GiB
for i in $(seq 1 60); do
  out=$(scripts/cs103.sh gpus 2>/dev/null)
  best=""; bestm=999999
  while IFS=, read -r idx used _; do
    idx=$(echo "$idx" | tr -d ' '); m=$(echo "$used" | tr -dc '0-9')
    [[ -n "$(uuid "$idx")" && -n "$m" ]] || continue
    if (( m <= LIMIT && m < bestm )); then best=$idx; bestm=$m; fi
  done <<< "$(echo "$out" | grep -E '^[1-5], [0-9]+ MiB')"
  echo "$(TZ=Asia/Seoul date '+%H:%M:%S') check $i: $(echo "$out" | grep -E '^[1-5], ' | cut -d, -f1,2 | tr '\n' ';') pick=${best:-none}"
  if [[ -n "$best" ]]; then
    U=$(uuid "$best")
    echo "launch on G$best ($bestm MiB used) $U"
    CS103_DEVICES=$U scripts/cs103.sh bg 1.1_V9VF2_smoke "cd code/v9vf2_0e96324 && /data/daehan/Flexible_WSP/.venv/bin/python 1.0/tools/run.py --git-commit $C --expect-code-hash $H --gpus $U --run-id 1.1_V9VF2_smoke --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms v9vf2_auto --rule-source description --pairs selective_factual_withholding:0:7"
    echo "launched at $(TZ=Asia/Seoul date '+%H:%M:%S')"
    exit 0
  fi
  sleep 60
done
echo "no card fit after 60 checks"
exit 2
