#!/bin/bash
# Keeps the Flexible WSP dashboard alive with nobody watching (theo 12-02 01:3x: "너가 돌아가지 않아도 알아서 되도록").
# Every 60 s it checks four things and starts again whatever is down:
#   1. the watch daemon loop (1.0/ops/watch_loop.sh: pulls results, rebuilds, checks and publishes every 180 s)
#   2. the local dashboard server 127.0.0.1:8767 (1.0/ops/dash_server.py)
#   3. the password gate 127.0.0.1:8771 and 4. the Cloudflare tunnel (scripts/dashboard_public.sh start)
# Run by launchd (~/Library/LaunchAgents/com.flexiblewsp.dashboard.plist, RunAtLoad + KeepAlive), so it also comes back
# after a reboot or a crash. It never touches experiment runs, other projects, or theo's status page.
#   start:  launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.flexiblewsp.dashboard.plist
#   stop:   launchctl bootout gui/$(id -u)/com.flexiblewsp.dashboard
cd "$(dirname "$0")/.." || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
LOG=1.0/ops/keepalive.log
say() { echo "[keepalive $(TZ=Asia/Seoul date '+%F %T') KST] $*" >> "$LOG"; }
alive() { [ -f "$1" ] && kill -0 "$(head -1 "$1")" 2>/dev/null; }
code() { curl -s -o /dev/null -m 5 -w '%{http_code}' "$1" 2>/dev/null; }
say "start (pid $$)"
# the Mac must not sleep while the dashboard serves (the 12-01 22:06 stop); ends with this script
caffeinate -is -w $$ > /dev/null 2>&1 &
while true; do
  if ! alive 1.0/ops/.watch_loop.pid; then
    say "watch loop down: starting"
    nohup 1.0/ops/watch_loop.sh > /dev/null 2>&1 < /dev/null &
  fi
  if [ "$(code http://127.0.0.1:8767/)" != "200" ]; then
    say "dashboard server down: starting"
    nohup python3 1.0/ops/dash_server.py >> 1.0/ops/dash_server.log 2>&1 < /dev/null &
    sleep 2
  fi
  tunnel_pid=$(sed -n 2p dashboard/.public_pids 2>/dev/null)
  if [ "$(code http://127.0.0.1:8771/)" != "401" ] || [ -z "$tunnel_pid" ] || ! kill -0 "$tunnel_pid" 2>/dev/null; then
    say "gate or tunnel down: starting"
    scripts/dashboard_public.sh start >> "$LOG" 2>&1
  fi
  # theo's server status page (https://status-1..., theo 12-02 02:1x "이거 당장 띄워"): restart when any part is down
  if scripts/status_page.sh status 2>/dev/null | grep -q "죽음\|꺼짐\|없음" || [ "$(code http://127.0.0.1:8775/)" != "401" ]; then
    say "status page down: starting"
    scripts/status_page.sh start >> "$LOG" 2>&1
  fi
  sleep 60
done
