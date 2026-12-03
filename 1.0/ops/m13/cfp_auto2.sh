#!/bin/bash
# main 12-03 08:1x (second instance of cfp_auto.sh for the fixed-AlphaEdit and v9gqn sources): paper-metric rescoring (verified code cfp_ff5736c) of each finished CounterFact source run, in a third slot.
# One ssh read per round: source state + whether its rescoring run exists. Launch at most one rescoring per round, only on a
# card where used + 12 GiB <= 78 (measured peak of this code: 10.4 GiB), GPU2 excluded (small-editor server). Never launches a
# rescoring whose run folder exists. Stop: touch 1.0/ops/m13/flags/cfp_auto2_stop. Log: 1.0/ops/m13/cfp_auto2.log
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
SRC="1.1_AEFIX_F48c_1 1.1_AEFIX_F48c_2 1.1_AEFIX_F48c_3 1.1_AEFIX_F48c_4 1.1_AEFIX_F48p_1 1.1_AEFIX_F48p_2 1.1_AEFIX_F48p_3 1.1_AEFIX_F48p_4 1.1_AEFIX_swh 1.1_AEFIX_F36_1 1.1_AEFIX_F36_2 1.1_AEFIX_F36_3 1.1_V9GQN_cf1 1.1_V9GQN_cf2"
ts() { TZ=Asia/Seoul date +%T; }
uuid() { case $1 in 1) echo GPU-50776127-27b1-9aa1-3419-85b292da4f04;; 3) echo GPU-a7b392fa-70f7-934d-38c5-898360e57d31;; 4) echo GPU-6c3df329-6760-6320-4613-e6a25973be69;; 5) echo GPU-446f0d79-347a-62cb-f394-be4a9f8b410e;; esac; }
for t in $(seq 400); do
  [ -f 1.0/ops/m13/flags/cfp_auto2_stop ] && { echo "$(ts) stop flag"; exit 0; }
  st=$(scripts/cs103.sh run "cd /data/daehan/Flexible_WSP/1.0/runs && for r in $SRC; do s=\$(python3 -c \"import json; print(json.load(open('\$r/status.json')).get('state'))\" 2>/dev/null || echo none); c=no; [ -e 1.1_CFP_\$r/manifest.json ] && c=yes; echo \"\$r \$s \$c\"; done; echo READ_OK" 2>/dev/null)
  echo "$st" | grep -q '^READ_OK$' || { sleep 60; continue; }
  todo=$(echo "$st" | awk '$2 == "ok" && $3 == "no" {print $1}' | head -1)
  left=$(echo "$st" | awk '$3 == "no"' | grep -vc READ_OK)
  [ "$left" = 0 ] && { echo "$(ts) all sources rescored"; exit 0; }
  if [ -n "$todo" ]; then
    snap=$(scripts/cs103.sh gpus 2>/dev/null); pick=""
    for ci in 5 1 3 4; do u=$(echo "$snap" | awk -F', *' -v i=$ci '$1 == i {print int(($2+0)/1024)}' | head -1); u=${u:-999}; [ $((u + 12)) -le 78 ] && { pick=$ci; break; }; done
    if [ -n "$pick" ]; then
      CU=$(uuid $pick)
      out=$(CS103_DEVICES=$CU scripts/cs103.sh bg "1.1_CFP_$todo" "cd code/cfp_ff5736c && /data/daehan/Flexible_WSP/.venv/bin/python 1.0/tools/run.py --git-commit ff5736cde1418cbec62586e9c3efca3942e74afb --expect-code-hash 6bf83541a66e8f37e68201eb25ac7c7c39954a4d08eef2f305f1d26c5047b934 --gpus $CU --run-id 1.1_CFP_$todo --job 1.0/tools/cf_prob_rescore.py --kind check -- --run-dir 1.0/runs/$todo" 2>&1 | tail -1)
      echo "1.1_CFP_$todo $pick" >> 1.0/ops/m13/fc_cards.txt
      echo "$(ts) 1.1_CFP_$todo on GPU$pick (${u} GiB before): $out"
    else
      echo "$(ts) $todo waits: no card with used + 12 <= 78"
    fi
  fi
  sleep 60
done
