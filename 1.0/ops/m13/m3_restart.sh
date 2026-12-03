#!/bin/bash
# main 12-02 03:3x (records/ops/2026-12-01.md "M3 드라이버 다시 띄우기 절차"; run only after the tool-description fix is
# committed on main and its independent review approved): push the committed code to cs103, check the hash, then restart
# ONE M3 driver with the code now on cs103.
#   bash 1.0/ops/m13/m3_restart.sh b      driver b: GPU3, ifeval_json_format + counterfact_P131
#   bash 1.0/ops/m13/m3_restart.sh a      driver a: GPU4, output_code_remapping + ifeval_english_lowercase
# Stops only this project's processes, by PID (cs103.sh stop: the driver's process tree = its 2B editor server and its smoke
# sessions). The new driver takes a new server run id (_<tag>_2, by itself) and new smoke run ids (--smoke-prefix).
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
TAG=${1:?usage: m3_restart.sh a|b}
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
G4=GPU-6c3df329-6760-6320-4613-e6a25973be69
case "$TAG" in
  a) G=$G4; IDX=4; TASKS=output_code_remapping,ifeval_english_lowercase ;;
  b) G=$G3; IDX=3; TASKS=ifeval_json_format,counterfact_P131 ;;
  *) echo "usage: $0 a|b"; exit 64 ;;
esac
ts() { TZ=Asia/Seoul date +%T; }
[ -z "$(git status --porcelain -- 1.0/tools 1.0/configs 1.0/prereg)" ] || { echo "$(ts) refused: uncommitted 1.0/tools|configs|prereg"; exit 2; }
H=$(git rev-parse HEAD); C=$(python3 1.0/tools/run.py --code-hash)
# 1. the committed code on cs103 (push10 is what go.sh's launch10 does too: the same tree, so the two cannot disagree)
for i in 1 2 3 4 5; do scripts/cs103.sh push10 >/dev/null 2>&1 && break; sleep 20; done
S=$(scripts/cs103.sh run ".venv/bin/python 1.0/tools/run.py --code-hash" 2>/dev/null | tail -1)
[ "$S" = "$C" ] || { echo "$(ts) ALERT cs103 code hash $S is not the Mac's $C: stop"; exit 3; }
echo "$H $C" > 1.0/ops/m13/cs103_code.txt
echo "$(ts) cs103 code: commit $H hash $C"
# 2. the old driver and everything it started
if scripts/cs103.sh gpus 2>/dev/null | grep -q "RUNNING 1.1_M3_driver_$TAG "; then
  scripts/cs103.sh stop "1.1_M3_driver_$TAG" 2>&1 | tail -3
fi
# 3. its card clear (< 3 GiB) before the new server loads
u=99999
for i in $(seq 36); do
  u=$(scripts/cs103.sh gpus 2>/dev/null | awk -F', *' -v i="$IDX" '$1 == i {print $2+0}' | head -1); u=${u:-99999}
  [ "$u" -lt 3072 ] && break
  sleep 10
done
[ "$u" -lt 3072 ] || { echo "$(ts) ALERT card $IDX still holds $u MiB: not starting"; exit 4; }
# 4. the new driver
scripts/cs103.sh run "cat > tmp/ops_agent/m3_driver_r.py" < 1.0/ops/m13/m3_driver.py >/dev/null 2>&1
scripts/cs103.sh bg "1.1_M3_driver_$TAG" ".venv/bin/python tmp/ops_agent/m3_driver_r.py --uuid $G --tasks $TASKS --tag $TAG --smoke-prefix 1.1_M3smoke2_ --commit $H --code $C" 2>&1 | tail -1
sleep 120
scripts/cs103.sh gpus 2>/dev/null | grep -E "^$IDX,|RUNNING 1.1_M3_driver_$TAG "
scripts/cs103.sh run "tail -4 logs/1.1_M3_driver_$TAG.out" 2>/dev/null | cut -c1-240
echo "$(ts) driver $TAG restarted"
