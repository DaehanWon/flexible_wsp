#!/bin/bash
# main 12-02 14:1x: the MLML queue for the v9 work (replaces the ad-hoc retry loops of 13:5x, which could not tell a
# successful submission from a refused one and came within a minute of submitting 1.1_M1NF_a twice; records/ops/2026-12-02.md).
# Same rules as mlml_queue_f.sh: ONE submission attempt per round, a run whose manifest already exists on MLML counts as
# done and is never submitted again, the worktree must be at its pinned commit with clean tools, a job whose gate flag is
# missing is passed over. The whole output of the submit call is searched for "job(s) submitted".
# Job lines are read from 1.0/ops/m13/mlml_queue_g.jobs at every round, so jobs can be appended while it runs:
#   name | gate flag (- = none) | worktree folder (next to this repo) | pinned commit (or HEAD) | --mem .. --time .. -- <run.py args>
# A line starting with # is skipped. A job named with the suffix @resume is a stopped run to continue: it is submitted
# (with --resume in its args) only when its status on MLML is not "running" and not "ok".
#   nohup bash 1.0/ops/m13/mlml_queue_g.sh >> 1.0/ops/m13/mlml_queue_g.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
BASE=$(cd "$(dirname "$0")/../../../.." && pwd)   # 12-03 handover: parent of the repo (was the Mac path)
JOBSF=1.0/ops/m13/mlml_queue_g.jobs
FLAGS=1.0/ops/m13/flags
ts() { TZ=Asia/Seoul date +%T; }
pinned() { [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] && git -C "$1" diff --quiet HEAD -- 1.0/tools 1.0/configs 1.0/prereg; }
state_of() { scripts/mlml.sh bengio run "python3 -c \"import json; print(json.load(open('1.0/runs/$1/status.json')).get('state'))\"" 2>/dev/null | tail -1; }
DONE=" "; idle=0
for t in $(seq 720); do
  left=0
  while IFS= read -r line <&3 || [ -n "$line" ]; do     # fd 3: the ssh calls inside must not eat the job lines
    case "$line" in ''|'#'*) continue ;; esac
    name=$(echo "$line" | cut -d'|' -f1 | tr -d ' '); gate=$(echo "$line" | cut -d'|' -f2 | tr -d ' ')
    wt=$(echo "$line" | cut -d'|' -f3 | tr -d ' '); pin=$(echo "$line" | cut -d'|' -f4 | tr -d ' ')
    spec=$(echo "$line" | cut -d'|' -f5- | sed 's/^ *//')
    case "$DONE" in *" $name "*) continue ;; esac
    left=$((left + 1))
    if [ "$gate" != "-" ] && [ ! -f "$FLAGS/$gate" ]; then continue; fi
    rid=${name%@resume}
    if [ "$rid" != "$name" ]; then
      st=$(state_of "$rid")
      case "$st" in running) continue ;; ok) echo "$(ts) $rid is ok: no resume"; DONE="$DONE$name "; continue ;; esac
    elif scripts/mlml.sh bengio run "test -e 1.0/runs/$rid/manifest.json" >/dev/null 2>&1; then
      echo "$(ts) $rid already exists on MLML: done"; DONE="$DONE$name "; continue
    fi
    WT="$BASE/$wt"
    [ "$pin" = HEAD ] && pin=$(git -C "$WT" rev-parse HEAD)     # checks and smokes: the worktree's commit at submission
    pinned "$WT" "$pin" || { echo "$(ts) ALERT worktree $wt is not at $pin (or its tools are dirty): $name waits"; break; }
    sf=$(mktemp "${TMPDIR:?}/mlmlq_spec.XXXXXX"); echo "$spec" > "$sf"
    out=$("$WT/scripts/mlml.sh" bengio pyn "$sf" 2>&1); rm -f "$sf"
    if echo "$out" | grep -q "job(s) submitted"; then
      echo "$(ts) $name submitted (code ${pin:0:7}): $(echo "$out" | grep 'job(s) submitted' | tail -1)"; DONE="$DONE$name "
    else
      echo "$(ts) $name not submitted: $(echo "$out" | tail -1)"
    fi
    break                        # one submission attempt per round
  done 3< "$JOBSF"
  if [ "$left" = 0 ]; then [ "$idle" = 1 ] || echo "$(ts) nothing left in $JOBSF: waiting for new lines"; idle=1; else idle=0; fi
  sleep 120
done
echo "$(ts) 24 h passed: stop"
