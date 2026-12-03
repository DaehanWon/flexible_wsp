#!/bin/bash
# Mac-side watcher (this agent, 12-03 15:0x):
#  a) once fwsp-geneval_rs_v9 has ended (its 40 GiB limit freed), launch geneval_rs_lorab (30 GiB) = lorab_cmd.sh on penguin
#  b) every ~4 min: fetch_lora.sh (finished bengio LoRA sessions -> Mac -> penguin, sha256 checked)
#  stops when 38 LoRA sessions are on penguin, at 17:50 KST, or on the flag file STOP_WATCH next to this script.
S=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
END=$(date -j -f "%Y-%m-%d %H:%M:%S %z" "2026-12-03 17:50:00 +0900" +%s)
launched=0; last_fetch=0
while :; do
  [ -f $S/STOP_WATCH ] && { echo "[watch] stop flag"; break; }
  [ $(date +%s) -ge $END ] && { echo "[watch] 17:50 KST"; break; }
  if [ $launched = 0 ]; then
    st=$(scripts/penguin.sh run 'systemctl --user is-active fwsp-geneval_rs_v9.scope; systemctl --user is-active fwsp-geneval_rs_lorab.scope' 2>/dev/null | tr '\n' ' ')
    case "$st" in
      inactive*|failed*)
        case "$st" in
          *" active"*) echo "[watch] lorab already active"; launched=1 ;;
          *) echo "[watch] $(TZ=Asia/Seoul date '+%H:%M:%S') v9 ended ($st): launching geneval_rs_lorab"
             scripts/penguin.sh bg geneval_rs_lorab 30 "$(cat $S/lorab_cmd.sh)" 2>&1 | tail -3 && launched=1 ;;
        esac ;;
    esac
  fi
  if [ $(( $(date +%s) - last_fetch )) -ge 240 ]; then
    last_fetch=$(date +%s)
    out=$(bash $S/fetch_lora.sh 2>&1); echo "$out"
    if echo "$out" | grep -q "bengio finished 38, on penguin 38"; then echo "[watch] all 38 on penguin"; [ $launched = 1 ] && break; fi
  fi
  sleep 30
done
echo "[watch] end $(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')"
