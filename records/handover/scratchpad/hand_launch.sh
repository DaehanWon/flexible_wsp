#!/bin/bash
# usage: hand_launch.sh <job name> <gpu index 1-5>; comments the job out of v9_cs103.jobs, checks memory, launches, records in the ledger
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
NAME=$1; CI=$2
case $CI in
  1) CU=GPU-50776127-27b1-9aa1-3419-85b292da4f04;; 2) CU=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9;;
  3) CU=GPU-a7b392fa-70f7-934d-38c5-898360e57d31;; 4) CU=GPU-6c3df329-6760-6320-4613-e6a25973be69;;
  5) CU=GPU-446f0d79-347a-62cb-f394-be4a9f8b410e;; *) echo "bad gpu"; exit 1;;
esac
LINE=$(grep "^$NAME |" 1.0/ops/m13/v9_cs103.jobs)
[ -n "$LINE" ] || { echo "no line $NAME"; exit 1; }
IFS='|' read -r n gate tree commit chash args <<< "$LINE"
tree=$(echo $tree); commit=$(echo $commit); chash=$(echo $chash); args=$(echo "$args" | sed 's/^ *//')
[ -e 1.0/ops/m13/flags/$(echo $gate) ] || { echo "gate $gate closed"; exit 1; }
u=$(scripts/cs103.sh gpus 2>/dev/null | awk -F', *' -v i="$CI" '$1 == i {print int(($2+0)/1024)}' | head -1); u=${u:-999}
[ $((u + 30)) -le 78 ] || { echo "GPU$CI at $u GiB: not launched"; exit 1; }
NOW=$(TZ=Asia/Seoul date '+%H:%M')
python3 - "$NAME" "$NOW" "$CI" "$u" <<'PY'
import sys, os
name, now, ci, u = sys.argv[1:]
p = "1.0/ops/m13/v9_cs103.jobs"
L = open(p).read().split("\n")
hits = [i for i, l in enumerate(L) if l.startswith(name + " |")]
assert len(hits) == 1
L[hits[0]] = f"# hand-launched 12-03 {now} on GPU{ci} ({u} GiB used + 30 est): " + L[hits[0]]
open(p + ".tmp", "w").write("\n".join(L)); os.replace(p + ".tmp", p)
PY
out=$(CS103_DEVICES=$CU scripts/cs103.sh bg "$NAME" "cd $tree && /data/daehan/Flexible_WSP/.venv/bin/python 1.0/tools/run.py --git-commit $commit --expect-code-hash $chash --gpus $CU $args" 2>&1 | tail -1)
echo "$NAME $CI" >> 1.0/ops/m13/fc_cards.txt
echo "$NOW $NAME on GPU$CI ($u GiB before): $out"
