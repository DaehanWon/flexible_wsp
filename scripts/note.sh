#!/bin/bash
# Appends one line to notes/research_log.csv with the KST time.
#   scripts/note.sh <kind> "<title>" "<content>" [version]
# kind: idea plan experiment result decision improvement change incident question verify
set -eu
cd "$(dirname "$0")/.."
[ "$#" -ge 3 ] || { echo "usage: $0 <kind> \"<title>\" \"<content>\" [version]" >&2; exit 64; }
case "$1" in idea|plan|experiment|result|decision|improvement|change|incident|question|verify) ;; *) echo "bad kind: $1" >&2; exit 64 ;; esac
q() { printf '"%s"' "$(printf '%s' "$1" | sed 's/"/""/g')"; }
printf '%s,%s,%s,%s,%s\n' "$(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M')" "$1" "$(q "$2")" "$(q "$3")" "${4:-}" >> notes/research_log.csv
