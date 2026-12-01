#!/bin/bash
# ops agent: start the main_13 hand-over watcher (go.sh auto) from a frozen copy of this folder, with nohup, so that a git
# operation on the repo never edits the running script; the log stays in the repo folder (1.0/ops/m13/go.log, not in git).
# Prints the watcher PID (also in <copy>/pid). usage: bash 1.0/ops/m13/start.sh [deadline HH:MM]
SRC=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO=$(CDPATH= cd -- "$SRC/../../.." && pwd)
RUN=${TMPDIR:?}/fwsp_m13_run_$(date +%Y%m%d%H%M%S)
mkdir -p "$RUN" && cp "$SRC/go.sh" "$SRC/check.py" "$SRC/smallsrv.py" "$RUN/" || exit 1
cd "$REPO" || exit 1
nohup bash "$RUN/go.sh" auto "${1:-09:00}" >> "$SRC/go.log" 2>&1 < /dev/null &
echo "$!" > "$RUN/pid"
echo "watcher PID $! (copy $RUN, log $SRC/go.log)"
