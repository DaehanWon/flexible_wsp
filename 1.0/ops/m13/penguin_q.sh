#!/bin/bash
# 12-04 17:4x KST penguin_q.sh: the job-list launcher for penguin (DGX Spark GB10, 121 GiB unified memory, the machine this
# orchestrator runs on). User 12-04 17:3x: "GB10 100도 제한으로 가자. 앞으로 GB10도 써." Rules:
#   - jobs: 1.0/ops/m13/penguin.jobs, read again every round, one job per line, the cs103 form plus a memory column:
#       name | gate flag in flags/ (- = none) | code folder under /home/penguin/Flexible_WSP | git commit | code hash | MemoryMax GiB | run.py args
#     MemoryMax GiB: at least the tool's own GPU cap + 6 (host side: Python, tokenizer, data; unified memory counts both).
#     The code folder's 1.0/runs and 1.0/cost must be symlinks to /home/penguin/Flexible_WSP/1.0/{runs,cost}, else ALERT, skipped.
#     lines are taken in order; the first line that is gated open, not started and does not fit now ends the round (the
#     order is kept). A run whose folder 1.0/runs/<name> already has manifest.json is never started twice.
#   - heat: a new job starts only while the hottest reading (nvidia-smi temperature.gpu and every
#     /sys/class/thermal/thermal_zone*/temp, millidegrees rounded up) is < 95 C, and not within 600 s of a heat stop by
#     penguin_heat.sh (which reads every 10 s, at >= 97 C stops our newest fwsp-* scope with SIGTERM and SIGKILLs it if it is
#     alive two readings later; 100 C is the line never to cross). The launcher starts nothing and logs an ALERT while
#     penguin_heat.sh is not running (pid file, kill -0, /proc/<pid>/cmdline names penguin_heat.sh).
#   - memory: memory in use now (free -g used) + the job's limit <= 115 GiB AND the limits of our live fwsp-* scopes + the
#     job's limit <= 115 GiB; at most MAXJ (3) of our scopes at once (GB10 is about 6x slower than an RTX PRO 6000).
#   - each job: systemd-run --user --scope --unit=fwsp-<name> -p MemoryMax=<GiB>G -p MemorySwapMax=0, through run.py
#     (manifest, status, ledger) in the code folder, whose code hash must equal the line's; WSP_GPU_FRAC = (limit - 6) / 121
#     (the torch cap the tools read; penguin_t3.cmds used 0.25 for 36 GiB); env as 1.0/tools/mech_patch_launch.sh;
#     log /home/penguin/Flexible_WSP/logs/<name>.out, limit /home/penguin/Flexible_WSP/logs/<name>.limit.
#   - our processes only: no sudo, pkill, killall; a job is stopped by systemctl --user kill --signal=TERM fwsp-<name>.scope.
# Start (both, no time limit):
#   setsid nohup bash 1.0/ops/m13/penguin_heat.sh >> 1.0/ops/m13/penguin_heat.log 2>&1 < /dev/null &
#   setsid nohup bash 1.0/ops/m13/penguin_q.sh >> 1.0/ops/m13/penguin_q.log 2>&1 < /dev/null &
# Stop: touch 1.0/ops/m13/flags/penguin_q_stop (running jobs go on; the heat watch has its own flag penguin_heat_stop).
# Test overrides (sleep jobs, no GPU): PQ_ROOT, PQ_JOBS, PQ_FLAGS, PQ_PY, PQ_CAP, PQ_MAXJ, PQ_SLEEP, PQ_TEMP_FILE, PQ_UNIT_PREFIX.
cd "$(dirname "$0")/../../.." || exit 1
R=${PQ_ROOT:-/home/penguin/Flexible_WSP}
JOBF=${PQ_JOBS:-1.0/ops/m13/penguin.jobs}
FLAGS=${PQ_FLAGS:-1.0/ops/m13/flags}
PY=${PQ_PY:-$R/.venv/bin/python}
CAP=${PQ_CAP:-115}; HOT=95; MAXJ=${PQ_MAXJ:-3}; SLEEP=${PQ_SLEEP:-60}; COOL=600; GAP=${PQ_GAP:-120}
UP=${PQ_UNIT_PREFIX:-fwsp-}
GB10=GPU-19c4fd37-eca1-02a0-67ab-4d6951ec50dc
PLACED=$R/logs/penguin_q.placed; HEATPID=$R/logs/penguin_heat.pid; HEATLAST=$R/logs/penguin_heat.last
ts() { TZ=Asia/Seoul date +%T; }
trim() { printf '%s' "$1" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//'; }
hottest() {
  if [ -n "${PQ_TEMP_FILE:-}" ]; then cat "$PQ_TEMP_FILE"; return; fi
  { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | grep -E '^[0-9]+$'
    for z in /sys/class/thermal/thermal_zone*/temp; do [ -r "$z" ] && echo $(( ($(cat "$z") + 999) / 1000 )); done; } | sort -n | tail -1
}
live() { systemctl --user list-units "${UP}*.scope" --state=active --no-legend --plain 2>/dev/null | awk '{print $1}' | sed "s/^$UP//; s/\.scope\$//"; }
ours_sum() { s=0; for n in $(live); do [ -f "$R/logs/$n.limit" ] && s=$((s + $(cat "$R/logs/$n.limit"))); done; echo $s; }
heat_alive() {   # pid file, the process alive, and it is penguin_heat.sh
  [ -f "$HEATPID" ] || return 1
  hp=$(cat "$HEATPID"); case "$hp" in ''|*[!0-9]*) return 1 ;; esac
  kill -0 "$hp" 2>/dev/null || return 1
  tr '\0' ' ' < "/proc/$hp/cmdline" 2>/dev/null | grep -q 'penguin_heat\.sh'
}
links_ok() {     # the code folder writes runs and ledger lines into the shared folders
  for x in runs cost; do
    [ -L "$1/1.0/$x" ] && [ "$(readlink -f "$1/1.0/$x")" = "$(readlink -f "$R/1.0/$x")" ] || return 1
  done
}
mkdir -p "$R/logs" "$R/tmp/xdg" "$R/tmp/nv"
mkdir "$FLAGS/penguin_q.lock" 2>/dev/null || { echo "$(ts) another penguin_q holds $FLAGS/penguin_q.lock: refusing to start"; exit 1; }
trap 'rmdir "$FLAGS/penguin_q.lock" 2>/dev/null' EXIT
export HF_HOME=$R/hf_home TMPDIR=$R/tmp XDG_CACHE_HOME=$R/tmp/xdg TRITON_CACHE_DIR=$R/tmp/triton \
  CUDA_CACHE_PATH=$R/tmp/nv TORCHINDUCTOR_CACHE_DIR=$R/tmp/inductor PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
echo "$(ts) start: jobs $JOBF, cap $CAP GiB, at most $MAXJ jobs, heat gate < $HOT C, cool-down $COOL s after a heat stop"
DONE=" "; last_launch=0
for t in $(seq 100000); do
  [ -f "$FLAGS/penguin_q_stop" ] && { echo "$(ts) stop flag: end"; exit 0; }
  [ -f "$JOBF" ] || { sleep "$SLEEP"; continue; }
  if ! heat_alive; then echo "$(ts) ALERT penguin_heat.sh is not running (pid file $HEATPID): nothing is started"; sleep "$SLEEP"; continue; fi
  now=$(date +%s)
  if [ -f "$HEATLAST" ] && [ $((now - $(cat "$HEATLAST"))) -lt $COOL ]; then echo "$(ts) heat stop $((now - $(cat "$HEATLAST"))) s ago: cooling down"; sleep "$SLEEP"; continue; fi
  [ $((now - last_launch)) -ge "$GAP" ] || { sleep "$SLEEP"; continue; }
  while IFS= read -r line <&3; do
    case "$line" in ''|'#'*) continue ;; esac
    IFS='|' read -r name gate tree commit chash lim args <<EOF
$line
EOF
    name=$(trim "$name"); gate=$(trim "$gate"); tree=$(trim "$tree"); commit=$(trim "$commit"); chash=$(trim "$chash")
    lim=$(trim "$lim"); args=$(trim "$args")
    [ -n "$name" ] && [ -n "$args" ] || continue
    case "$DONE" in *" $name "*) continue ;; esac
    case "$lim" in ''|*[!0-9]*) echo "$(ts) ALERT $name: memory column '$lim' is not a number: skipped"; DONE="$DONE$name "; continue ;; esac
    [ "$gate" = "-" ] || [ -f "$FLAGS/$gate" ] || continue
    if [ -e "$R/1.0/runs/$name/manifest.json" ] || live | grep -q -x -F -- "$name"; then DONE="$DONE$name "; continue; fi
    n_live=$(live | wc -l); used=$(free -g | awk '/Mem:/ {print $3}'); ours=$(ours_sum); temp=$(hottest)
    case "$used$ours$temp" in *[!0-9]*|'') echo "$(ts) could not read memory/temperature ($used, $ours, $temp): round skipped"; break ;; esac
    [ "$n_live" -lt "$MAXJ" ] || break
    [ "$temp" -lt $HOT ] || { echo "$(ts) $name waits: hottest $temp C >= $HOT C"; break; }
    [ $((used + lim)) -le "$CAP" ] || { echo "$(ts) $name waits: $used GiB in use + $lim > $CAP"; break; }
    [ $((ours + lim)) -le "$CAP" ] || { echo "$(ts) $name waits: our limits $ours GiB + $lim > $CAP"; break; }
    [ -d "$R/$tree" ] || { echo "$(ts) ALERT $name: no code folder $R/$tree: skipped"; DONE="$DONE$name "; continue; }
    links_ok "$R/$tree" || { echo "$(ts) ALERT $name: $tree/1.0/runs or 1.0/cost is not a link to $R/1.0/runs, $R/1.0/cost: skipped"; DONE="$DONE$name "; continue; }
    h=$(cd "$R/$tree" && "$PY" 1.0/tools/run.py --code-hash 2>/dev/null | tail -1)
    [ "$h" = "$chash" ] || { echo "$(ts) ALERT $name: $tree code hash '$h' is not $chash: skipped"; DONE="$DONE$name "; continue; }
    frac=$(awk -v l="$lim" 'BEGIN {f = (l - 6) / 121; if (f < 0.05) f = 0.05; printf "%.3f", f}')
    echo "$lim" > "$R/logs/$name.limit"
    systemctl --user reset-failed "$UP$name.scope" 2>/dev/null || true
    (cd "$R/$tree" && WSP_GPU_FRAC=$frac setsid nohup systemd-run --user --scope --quiet --unit="$UP$name" \
       -p MemoryMax="${lim}G" -p MemorySwapMax=0 -- \
       bash -c "'$PY' 1.0/tools/run.py --git-commit $commit --expect-code-hash $chash --gpus $GB10 $args" \
       > "$R/logs/$name.out" 2>&1 < /dev/null &)
    echo "$name $(date +%s) $lim" >> "$PLACED"
    last_launch=$(date +%s)
    echo "$(ts) $name started in $UP$name.scope (MemoryMax ${lim}G, WSP_GPU_FRAC $frac): before: $used GiB in use, our limits $ours GiB, $n_live of ours live, hottest $temp C"
    DONE="$DONE$name "
    break
  done 3< "$JOBF"
  sleep "$SLEEP"
done
echo "$(ts) ALERT round limit reached"
