#!/bin/bash
# 12-04 17:4x KST penguin_heat.sh: the heat watch of penguin (GB10). User 12-04 17:3x: 100 C is the line never to cross.
# Every 10 s (independent check 12-04 17:5x: was 30 s): hottest = max(nvidia-smi temperature.gpu, every
# /sys/class/thermal/thermal_zone*/temp in millidegrees rounded UP to C). At >= 97 C (was 99; 3 C below the 100 C line) it
# stops our NEWEST live fwsp-* user scope not yet stopped (by its start time) with systemctl --user kill --signal=TERM,
# records it, writes the time to logs/penguin_heat.last (penguin_q.sh then starts nothing for 600 s) and reads again 10 s
# later (one scope per reading, so the next newest goes only if it is still >= 97 C). A scope that is still alive at the
# second reading after its TERM gets SIGKILL (systemctl --user kill --signal=KILL), recorded. >= 95 C is logged as a
# warning; every 10 minutes one status line.
# Our scopes only (fwsp-*); no sudo, pkill, killall. penguin_q.sh starts nothing while this is not running (pid file).
#   setsid nohup bash 1.0/ops/m13/penguin_heat.sh >> 1.0/ops/m13/penguin_heat.log 2>&1 < /dev/null &
# Stop: touch 1.0/ops/m13/flags/penguin_heat_stop
# Test overrides: PQ_ROOT, PQ_FLAGS, PQ_TEMP_FILE, PQ_UNIT_PREFIX, PQ_PERIOD, PQ_STOP_AT.
cd "$(dirname "$0")/../../.." || exit 1
R=${PQ_ROOT:-/home/penguin/Flexible_WSP}
FLAGS=${PQ_FLAGS:-1.0/ops/m13/flags}
UP=${PQ_UNIT_PREFIX:-fwsp-}
PERIOD=${PQ_PERIOD:-10}; STOP_AT=${PQ_STOP_AT:-97}; WARN=95
PIDF=$R/logs/penguin_heat.pid; LAST=$R/logs/penguin_heat.last; EVENTS=$R/logs/penguin_heat.events
ts() { TZ=Asia/Seoul date '+%m-%d %T'; }
hottest() {
  if [ -n "${PQ_TEMP_FILE:-}" ]; then cat "$PQ_TEMP_FILE"; return; fi
  { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | grep -E '^[0-9]+$'
    for z in /sys/class/thermal/thermal_zone*/temp; do [ -r "$z" ] && echo $(( ($(cat "$z") + 999) / 1000 )); done; } | sort -n | tail -1
}
newest() {   # our live scopes, newest first (ActiveEnterTimestampMonotonic)
  for u in $(systemctl --user list-units "${UP}*.scope" --state=active --no-legend --plain 2>/dev/null | awk '{print $1}'); do
    echo "$(systemctl --user show -p ActiveEnterTimestampMonotonic --value "$u" 2>/dev/null || echo 0) $u"
  done | sort -rn | awk '{print $2}'
}
mkdir -p "$R/logs"
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "$(ts) penguin_heat.sh already runs (pid $(cat "$PIDF")): refusing"; exit 1; fi
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT
echo "$(ts) heat watch start: every ${PERIOD} s, stop the newest of our ${UP}* scopes at >= ${STOP_AT} C (KILL if alive 2 readings after TERM), warn at >= ${WARN} C"
declare -A TERMED=()
n=0
while true; do
  [ -f "$FLAGS/penguin_heat_stop" ] && { echo "$(ts) stop flag: end"; exit 0; }
  for u in "${!TERMED[@]}"; do                                  # escalation: alive at the 2nd reading after TERM -> KILL
    if systemctl --user is-active --quiet "$u" 2>/dev/null; then
      TERMED[$u]=$((TERMED[$u] + 1))
      if [ "${TERMED[$u]}" -ge 2 ]; then
        systemctl --user kill --signal=KILL "$u" 2>/dev/null; rc=$?
        echo "$(ts) ALERT $u still alive 2 readings after SIGTERM: SIGKILL (rc $rc)" | tee -a "$EVENTS"
        unset "TERMED[$u]"
      fi
    else
      echo "$(ts) $u ended after SIGTERM" | tee -a "$EVENTS"
      unset "TERMED[$u]"
    fi
  done
  t=$(hottest)
  case "$t" in ''|*[!0-9]*) echo "$(ts) ALERT temperature not readable ('$t')"; sleep "$PERIOD"; continue ;; esac
  if [ "$t" -ge "$STOP_AT" ]; then
    u=""
    for c in $(newest); do [ -n "${TERMED[$c]+x}" ] || { u=$c; break; }; done   # the newest not stopped yet
    if [ -n "$u" ]; then
      systemctl --user kill --signal=TERM "$u" 2>/dev/null; rc=$?
      TERMED[$u]=0
      date +%s > "$LAST"
      echo "$(ts) ALERT hottest $t C >= $STOP_AT C: SIGTERM to $u (rc $rc)" | tee -a "$EVENTS"
    else
      date +%s > "$LAST"
      echo "$(ts) ALERT hottest $t C >= $STOP_AT C and no other of our ${UP}* scopes to stop (pending: ${!TERMED[*]})" | tee -a "$EVENTS"
    fi
  elif [ "$t" -ge "$WARN" ]; then
    echo "$(ts) warning: hottest $t C (>= $WARN C), our scopes: $(newest | tr '\n' ' ')"
  fi
  n=$((n + 1))
  [ $((n % 20)) = 0 ] && echo "$(ts) status: hottest $t C, used $(free -g | awk '/Mem:/ {print $3}') GiB, our scopes: $(newest | tr '\n' ' ')"
  sleep "$PERIOD"
done
