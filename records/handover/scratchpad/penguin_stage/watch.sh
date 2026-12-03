#!/bin/bash
# One line per poll for the penguin smoke 1.1_PG_smoke_cf; exits when the run is no longer running.
# Usage: watch.sh <interval seconds>
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
IV=${1:-180}
while true; do
  line=$(scripts/penguin.sh run 'R=code/v9_e8ef3e7/1.0/runs/1.1_PG_smoke_cf; CG=/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/fwsp-pg_smoke.scope;
    st=$(python3 -c "import json;d=json.load(open(\"$R/status.json\"));print(d.get(\"state\"),d.get(\"stage\"),d.get(\"max_memory_allocated_gib\"),d.get(\"memory_reserved_gib_now\"))" 2>/dev/null);
    cg=none; [ -r $CG/memory.current ] && cg="$(( $(cat $CG/memory.current) / 1048576 ))MiB/peak$(( $(cat $CG/memory.peak) / 1048576 ))MiB";
    err=$(grep -c -E "Traceback|Error|Killed|out of memory|OOM" $R/log.txt 2>/dev/null);
    last=$(tail -c 2000 $R/log.txt | tr "\r" "\n" | grep -v "^\s*$" | tail -1 | cut -c1-140);
    echo "$(TZ=Asia/Seoul date +%T) state=[$st] cg=$cg used=$(free -g | awk "/Mem:/ {print \$3}")G temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) errlines=$err last=$last"' < /dev/null 2>&1 | tail -1)
  echo "$line"
  case "$line" in *"state=[running"*) ;; *"state=[]"*) ;; *) exit 0 ;; esac
  sleep "$IV"
done
