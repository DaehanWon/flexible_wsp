#!/bin/bash
# Launch gate for geneval_rs_lora1e3 (main's request 15:5x: the FMDIAG runs get penguin memory first).
# Every 2 min: launch only when fmdiag_launch.log says "all 6 started", or penguin status lists all 6 fmdiag-* jobs
# (alive or already finished). Then scripts/penguin.sh bg (its own 115 GiB / 95 C preflight still applies).
# Ends when launched, at 23:00 KST, or on the flag file STOP_L1E3 next to this script.
S=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
END=$(date -j -f "%Y-%m-%d %H:%M:%S %z" "2026-12-03 23:00:00 +0900" +%s)
while :; do
  [ -f $S/STOP_L1E3 ] && { echo "[l1e3] stop flag"; break; }
  [ $(date +%s) -ge $END ] && { echo "[l1e3] 23:00 KST, not launched"; break; }
  ok=0
  grep -q "all 6 started" $S/fmdiag_launch.log 2>/dev/null && ok=1
  if [ $ok = 0 ]; then
    n=$(scripts/penguin.sh status 2>/dev/null | grep -cE '^fmdiag-b[123]-l(412|34)[[:space:]]+(alive|dead)')
    [ "$n" -ge 6 ] && ok=1
    echo "[l1e3] $(TZ=Asia/Seoul date '+%H:%M:%S') fmdiag jobs listed $n of 6"
  fi
  if [ $ok = 1 ]; then
    echo "[l1e3] $(TZ=Asia/Seoul date '+%H:%M:%S') fmdiag all started: launching geneval_rs_lora1e3"
    out=$(scripts/penguin.sh bg geneval_rs_lora1e3 30 "$(cat $S/lora1e3_cmd.sh)" 2>&1); echo "$out" | tail -3
    echo "$out" | grep -q "^started geneval_rs_lora1e3" && break
  fi
  sleep 120
done
echo "[l1e3] end $(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')"
