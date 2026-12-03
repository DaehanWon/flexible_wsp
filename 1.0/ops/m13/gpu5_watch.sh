#!/bin/bash
# main 12-03 02:3x: theo "gpu cs103 5번도 써도돼. process 다 없어지면 사용 바로시작". Read-only watcher: every 60 s it reads
# cs103 GPU5's memory.used and utilization (nvidia-smi --id=<GPU5 UUID>, no process list). When both are idle on two reads in
# a row (memory.used < 1024 MiB and utilization 0 %), it writes 1.0/ops/m13/flags/gpu5_free and ends. The launcher
# (v9_cs103d.sh) adds GPU5 to its cards only while that flag exists. It never starts or stops anything on the server.
#   nohup bash 1.0/ops/m13/gpu5_watch.sh >> 1.0/ops/m13/gpu5_watch.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
G5=GPU-446f0d79-347a-62cb-f394-be4a9f8b410e
FLAG=1.0/ops/m13/flags/gpu5_free
ts() { TZ=Asia/Seoul date +%T; }
[ -f "$FLAG" ] && { echo "$(ts) $FLAG already there: nothing to do"; exit 0; }
idle=0
for t in $(seq 1440); do                                   # at most 24 h
  line=$(scripts/cs103.sh run "nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits --id=$G5" < /dev/null 2>/dev/null | grep -E '^[0-9]+, *[0-9]+$' | tail -1)
  if [ -z "$line" ]; then echo "$(ts) read failed (connection?)"; idle=0; sleep 60; continue; fi
  mem=$(echo "$line" | cut -d, -f1 | tr -dc 0-9); util=$(echo "$line" | cut -d, -f2 | tr -dc 0-9)
  if [ "$mem" -lt 1024 ] && [ "$util" -eq 0 ]; then idle=$((idle + 1)); else idle=0; fi
  [ $((t % 10)) -eq 1 ] && echo "$(ts) GPU5 ${mem} MiB, ${util} % (idle reads in a row: $idle)"
  if [ "$idle" -ge 2 ]; then touch "$FLAG"; echo "$(ts) GPU5 idle on two reads in a row (${mem} MiB, ${util} %): wrote $FLAG"; exit 0; fi
  sleep 60
done
echo "$(ts) 24 h passed without GPU5 becoming idle: stop"
