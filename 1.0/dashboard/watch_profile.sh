#!/usr/bin/env bash
# Re-publish the dashboard whenever a run finishes (user 2026-12-03: "갱신주기는 실험 run이 끝날 때마다").
# Every 120 s: read run states on cs103 and penguin (status.json only). When a run that was running is no longer
# running, or the dashboard data files change, run publish_profile.sh.
#   nohup bash 1.0/dashboard/watch_profile.sh >> /home/penguin/Flexible_WSP/logs/watch_profile.log 2>&1 &
# Stop: touch 1.0/ops/m13/flags/watch_profile_stop
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
STOP=1.0/ops/m13/flags/watch_profile_stop
STATE=/home/penguin/Flexible_WSP/logs/watch_profile.state
mkdir -p "$(dirname "$STATE")"
ts() { TZ=Asia/Seoul date '+%m-%d %H:%M:%S'; }
prev_running=""; prev_data=""
[ -f "$STATE" ] && prev_running=$(cat "$STATE")
echo "$(ts) watch_profile start pid $$"
while [ ! -f "$STOP" ]; do
  snap=$(timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=20 cs103 'cd /data/daehan/Flexible_WSP/1.0/runs && python3 - cs103' \
           < 1.0/dashboard/profile_snapshot.py 2>/dev/null)
  if [ -n "$snap" ]; then
    psnap=$(python3 1.0/dashboard/profile_snapshot.py penguin /home/penguin/Flexible_WSP/1.0/runs 2>/dev/null || echo "[]")
    running=$(printf '%s\n%s\n' "$snap" "$psnap" | python3 -c '
import json,sys
ids=set()
for ln in sys.stdin:
    ln=ln.strip()
    if ln:
        ids|={r["run_id"] for r in json.loads(ln) if r.get("state")=="running"}
print(" ".join(sorted(ids)))')
    finished=$(comm -23 <(tr ' ' '\n' <<<"$prev_running" | sed '/^$/d' | sort) <(tr ' ' '\n' <<<"$running" | sed '/^$/d' | sort) | tr '\n' ' ')
    data=$(cat 1.0/dashboard/profile_data/*.json 1.0/dashboard/profile_data/experiments/*.json 2>/dev/null | md5sum | cut -c1-12)
    if [ -n "$finished" ] || [ "$data" != "$prev_data" ]; then
      echo "$(ts) finished: ${finished:-none}; data ${data}; publishing"
      bash 1.0/dashboard/publish_profile.sh 2>&1 | tail -3
      prev_data=$(cat 1.0/dashboard/profile_data/*.json 1.0/dashboard/profile_data/experiments/*.json 2>/dev/null | md5sum | cut -c1-12)
    fi
    prev_running=$running
    echo "$prev_running" > "$STATE"
  else
    echo "$(ts) cs103 snapshot failed"
  fi
  sleep 120
done
echo "$(ts) stop flag seen, exiting"
