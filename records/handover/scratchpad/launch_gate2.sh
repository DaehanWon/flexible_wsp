#!/bin/bash
# Launch gate 2 (this agent, 12-03 16:2x; replaces launch_l1e3_gate.sh). Main's rule 15:5x: no new penguin job of ours
# until all 6 FMDIAG runs have started ("all 6 started" in fmdiag_launch.log, or 6 fmdiag-* jobs alive/dead in status).
# After that, in this order (each through scripts/penguin.sh bg, whose 115 GiB / 95 C preflight still applies):
#   1. geneval_rs_lorac  (30 GiB): the 7 lora_ours_ref sessions (lr 2e-4) that arrived after lorab's round 1 started
#   2. geneval_rs_lorad  (30 GiB): once lorab has ended, the 4 such lora_cd_ref sessions, then (after lorac and lorab) one
#                                  final aggregate call over all 38 -> result.json, table.txt
#   3. geneval_rs_lora1e3 (30 GiB): once lorac and lorad have ended, the lr 1e-3 loop (lora1e3_cmd.sh)
# Every 60 s; ends when 3 is launched, at 23:00 KST, or on the flag file STOP_GATE2 next to this script.
S=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
END=$(date -j -f "%Y-%m-%d %H:%M:%S %z" "2026-12-03 23:00:00 +0900" +%s)
ts() { TZ=Asia/Seoul date '+%H:%M:%S'; }
fm=0; c=0; d=0
act() { scripts/penguin.sh run "systemctl --user is-active fwsp-$1.scope" 2>/dev/null | tail -1; }
off() { case "$(act $1)" in inactive|failed) return 0 ;; *) return 1 ;; esac; }   # unknown (ssh failure) counts as not ended
launch() {  # name cmdfile
  out=$(scripts/penguin.sh bg "$1" 30 "$(cat $S/$2)" 2>&1); echo "[gate2] $(ts) $1: $(echo "$out" | tail -1)"
  echo "$out" | grep -q "^started $1"
}
while :; do
  [ -f $S/STOP_GATE2 ] && { echo "[gate2] stop flag"; break; }
  [ $(date +%s) -ge $END ] && { echo "[gate2] 23:00 KST"; break; }
  if [ $fm = 0 ]; then
    grep -q "all 6 started" $S/fmdiag_launch.log 2>/dev/null && fm=1
    if [ $fm = 0 ]; then
      n=$(scripts/penguin.sh status 2>/dev/null | grep -cE '^fmdiag-b[123]-l(412|34)[[:space:]]+(alive|dead)')
      [ "$n" -ge 6 ] && fm=1
      echo "[gate2] $(ts) fmdiag jobs listed $n of 6"
    fi
    [ $fm = 1 ] && echo "[gate2] $(ts) fmdiag all started"
  fi
  if [ $fm = 1 ] && [ $c = 0 ]; then launch geneval_rs_lorac lorac_cmd.sh && c=1; fi
  if [ $c = 1 ] && [ $d = 0 ] && off geneval_rs_lorab; then launch geneval_rs_lorad lorad_cmd.sh && d=1; fi
  if [ $d = 1 ] && off geneval_rs_lorac && off geneval_rs_lorad; then
    launch geneval_rs_lora1e3 lora1e3_cmd.sh && break
  fi
  sleep 60
done
echo "[gate2] end $(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')"
