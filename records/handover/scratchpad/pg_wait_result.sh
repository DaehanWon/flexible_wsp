#!/bin/bash
# wait (up to ~3 h) until the penguin smoke run 1.1_V9NL412_pgsmoke leaves the running state, logging each session end,
# then write per-session stage times next to this script (pg_smoke_result.txt)
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
D=/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/6f269fa5-46aa-43c8-9cb6-5fdd3f792d63/scratchpad
OUT=$D/pg_smoke_result.txt
prevk=""
for i in $(seq 1 90); do
  line=$(scripts/penguin.sh run 'python3 -c "import json; d=json.load(open(\"1.0/runs/1.1_V9NL412_pgsmoke/status.json\")); print(d.get(\"state\"), d.get(\"k\"), d.get(\"errors\"), d.get(\"max_memory_allocated_gib\"), d.get(\"updated_at\"))"' 2>/dev/null | tail -1)
  k=$(echo "$line" | awk '{print $2}')
  if [ -n "$k" ] && [ "$k" != "$prevk" ]; then echo "$(TZ=Asia/Seoul date '+%F %T') state k errors peakGiB updated: $line" >> "$OUT"; prevk=$k; fi
  case "$line" in running*|"") sleep 120 ;; *) break ;; esac
done
echo "$(TZ=Asia/Seoul date '+%F %T') final: $line" >> "$OUT"
scripts/penguin.sh run 'cd 1.0/runs && python3 -' < "$D/pg_stages.py" >> "$OUT" 2>&1
scripts/penguin.sh run 'cat 1.0/runs/1.1_V9NL412_pgsmoke/status.json' >> "$OUT" 2>&1
echo "done" >> "$OUT"
