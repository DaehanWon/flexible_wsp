#!/bin/bash
# watch the penguin smoke run 1.1_V9NL412_pgsmoke: one line per change of (scope, state, k, errors); exit on any terminal state
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
prev=""
fails=0
while true; do
  line=$(scripts/penguin.sh run 'a=$(systemctl --user is-active fwsp-1.1_V9NL412_pgsmoke.scope 2>/dev/null); s=$(python3 -c "import json; d=json.load(open(\"1.0/runs/1.1_V9NL412_pgsmoke/status.json\")); print(d.get(\"state\"), d.get(\"k\"), d.get(\"n\"), d.get(\"errors\"), d.get(\"max_memory_allocated_gib\"))" 2>/dev/null); echo "$a $s"' 2>/dev/null | tail -1)
  if [ -z "$line" ]; then
    fails=$((fails + 1))
    [ $fails -ge 5 ] && { echo "$(TZ=Asia/Seoul date +%H:%M:%S) penguin unreachable 5 times in a row"; exit 2; }
    sleep 60; continue
  fi
  fails=0
  key=$(echo "$line" | awk '{print $1, $2, $3, $5}')
  if [ "$key" != "$prev" ]; then
    echo "$(TZ=Asia/Seoul date +%H:%M:%S) scope/state/k/n/errors/peakGiB: $line"
    prev=$key
  fi
  case "$line" in
    "active running"*) ;;
    *) exit 0 ;;
  esac
  sleep 60
done
