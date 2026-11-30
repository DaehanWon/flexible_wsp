#!/bin/bash
# Live dashboard at http://localhost:8767: the collector loop and a static web server over dashboard/www only
# (dashboard/.auth and process files stay outside the served folder).
#   scripts/dashboard.sh          start (idempotent)        scripts/dashboard.sh stop
cd "$(dirname "$0")/.."
P=dashboard/.pids
if [ "${1:-}" = stop ]; then [ -f $P ] && kill $(cat $P) 2>/dev/null; rm -f $P; exit 0; fi
if [ -f $P ] && kill -0 $(head -1 $P) 2>/dev/null; then echo "already running: http://localhost:8767"; exit 0; fi
nohup bash -c 'while true; do dashboard/collect.sh; echo "collector exited $(date), restarting"; sleep 5; done' > dashboard/.collect.log 2>&1 < /dev/null & echo $! > $P
nohup python3 -m http.server 8767 --bind 127.0.0.1 --directory dashboard/www > /dev/null 2>&1 < /dev/null & echo $! >> $P
echo "http://localhost:8767"
