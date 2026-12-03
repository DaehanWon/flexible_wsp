#!/bin/bash
# Mac-side fetch watcher 2 (this agent, 12-03 15:5x; replaces watch_lora.sh whose launch duty was done at 15:17):
# every ~4 min fetch_lora.sh (finished LoRA sessions lr 2e-4 from bengio/cs103 and lr 1e-3 from cs103 -> Mac -> penguin,
# sha256 checked). Ends at 23:50 KST or on the flag file STOP_WATCH2 next to this script.
S=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
END=$(date -j -f "%Y-%m-%d %H:%M:%S %z" "2026-12-03 23:50:00 +0900" +%s)
while :; do
  [ -f $S/STOP_WATCH2 ] && { echo "[watch2] stop flag"; break; }
  [ $(date +%s) -ge $END ] && { echo "[watch2] 23:50 KST"; break; }
  bash $S/fetch_lora.sh 2>&1
  for t in $(seq 8); do [ -f $S/STOP_WATCH2 ] && break; sleep 30; done
done
echo "[watch2] end $(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')"
