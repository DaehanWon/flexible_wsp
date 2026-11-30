#!/bin/bash
# Outer restart loop for the watch daemon (directive v2 §4.5): if watch.py dies, start it again after 10 s.
#   start:  nohup 1.0/ops/watch_loop.sh > /dev/null 2>&1 &
#   stop:   kill $(cat 1.0/ops/.watch_loop.pid)      (then watch.py ends at its next cycle check or by its own PID)
# Output of watch.py goes to 1.0/ops/watch.log (written by watch.py) and 1.0/ops/watch_loop.out.
cd "$(dirname "$0")/../.." || exit 1
P=1.0/ops/.watch_loop.pid
if [ -f "$P" ] && kill -0 "$(cat "$P")" 2>/dev/null; then echo "watch loop already running (pid $(cat "$P"))"; exit 0; fi
echo $$ > "$P"
trap 'rm -f "$P"; kill "$child" 2>/dev/null; exit 0' TERM INT
while true; do
  python3 1.0/ops/watch.py >> 1.0/ops/watch_loop.out 2>&1 &
  child=$!
  wait "$child"
  echo "watch.py exited rc=$? at $(TZ=Asia/Seoul date '+%F %T') KST; restarting in 10 s" >> 1.0/ops/watch_loop.out
  sleep 10
done
