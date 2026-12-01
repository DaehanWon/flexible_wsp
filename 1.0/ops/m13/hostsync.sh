#!/bin/bash
# ops agent (12-01 22:5x, main: watch.py is off since the Mac restart and is another session's; only the host records
# the analysis needs): every 10 min, the same host fetch watch.py makes each cycle (watch.hosts(): GB10/MLML run status
# and diagnostics into 1.0/runs_hosts, their sessions' result/manifest, the host ledgers into 1.0/cost/hosts), plus
# mlml.sh pull10 of the MLML runs that are running and penguin.sh syncruns; then one line per host run: state, minutes
# since its last progress. Runs until every 1.1_M1 run on MLML has ended (at most 14 h). Log: 1.0/ops/m13/hostsync.log
# (not in git). usage: nohup bash 1.0/ops/m13/hostsync.sh >> 1.0/ops/m13/hostsync.log 2>&1 &
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
for i in $(seq 84); do
  echo "=== $(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')"
  python3 -c "import sys; sys.path.insert(0, '1.0/ops'); import watch; o = watch.hosts(); print('hosts', {k: (len(v.get('jobs', [])) if isinstance(v, dict) else v) for k, v in o.items()})" 2>&1 | tail -2
  running=$(scripts/mlml.sh bengio run 'for f in 1.0/runs/*/status.json; do grep -q "\"state\": \"running\"" $f && basename $(dirname $f); done' 2>/dev/null)
  for r in $running; do scripts/mlml.sh bengio pull10 "$r" 2>&1 | tail -1; done
  # 12-01 22:5x (main: the M1 notebook reads 1.0/runs_hosts/1.1_M1*/sessions/m1*__*/result.json): the M1 runs' session
  # records (result.json and manifest.json only, no edits.npz) into 1.0/runs_hosts/<run>/sessions/<sid>/, and (22:5x, main:
  # the audit tells a stalled run from a running one by them) each M1 run's progress.json and status.json into <run>/
  mkdir -p 1.0/runs_hosts
  scripts/mlml.sh bengio run 'cd 1.0/runs && ls -d 1.1_M1* >/dev/null 2>&1 && tar cf - $(ls 1.1_M1*/progress.json 1.1_M1*/status.json 1.1_M1*/sessions/m1*__*/result.json 1.1_M1*/sessions/m1*__*/manifest.json 2>/dev/null)' 2>/dev/null | tar xf - -C 1.0/runs_hosts 2>/dev/null
  echo "  M1 session records in runs_hosts: $(ls 1.0/runs_hosts/1.1_M1*/sessions/m1*__*/result.json 2>/dev/null | wc -l | tr -d ' ')"
  scripts/penguin.sh syncruns 2>&1 | tail -1
  python3 - <<'PY'
import json, time, datetime as dt
from pathlib import Path
now = time.time()
for f in sorted(Path("1.0/runs_hosts").glob("*/status.json")):
    try:
        d = json.loads(f.read_text())
    except Exception:
        continue
    if d.get("state") != "running":
        continue
    lp = d.get("last_progress_at") or d.get("updated_at")
    try:
        age = (now - dt.datetime.fromisoformat(lp).timestamp()) / 60
    except Exception:
        age = -1
    print(f"  {f.parent.name} running k {d.get('k')}/{d.get('n')} progress {age:.0f} min ago" + ("  <-- over 30 min" if age > 30 else ""))
PY
  m1=$(scripts/mlml.sh bengio run 'for f in 1.0/runs/1.1_M1_*/status.json; do grep -o "\"state\": \"[a-z_]*\"" $f | head -1; done' 2>/dev/null)
  echo "  1.1_M1 states: $(echo $m1 | tr '\n' ' ')"
  if [ -n "$m1" ] && ! echo "$m1" | grep -q running && [ "$i" -gt 6 ]; then echo "no 1.1_M1 run running: stop"; break; fi
  sleep 600
done
