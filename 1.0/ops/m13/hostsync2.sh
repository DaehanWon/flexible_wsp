#!/bin/bash
# ops agent 12-03 14:4x: hostsync.sh, fixed (hostsync.sh is stopped; this one replaces it). Every 10 min:
#  1. watch.hosts() as before (GB10/MLML status, host ledgers, host session records).
#  2. Both MLML servers, hinton and bengio. They do NOT share a disk (each has its own local /work, checked 14:3x), and our
#     queue (mlml_queue_g.sh -> mlml.sh pyn) submits with --partition=bengio only, so today every run is on bengio; hinton is
#     read too so that a run there is never missed.
#  3. The fix: hostsync.sh pulled only the runs whose status said "running", so a run that ended between two rounds kept
#     its last "running" copy on the Mac (1.1_MRS_lora_ocr: ok at 14:21, the Mac copy stayed "running" from 14:12). Now every
#     1.1_M* run whose server status.json differs from the Mac copy (state or updated_at), or has no Mac copy, is pulled
#     (mlml.sh pull10 -> 1.0/runs/mlml_<server>/<run>/, files under 20 MB).
#  4. Those runs' small files also go to cs103 1.0/runs/mlml/<run>/, where the main's analysis scripts run: status, progress,
#     manifest, config, sessions/*/result.json, and sessions/*/edits.npz of the 1.1_MRS_*/1.1_MFRESH2_* runs (no transcripts,
#     no .lock: run.py --alive on cs103 reads */.lock). One tar over `cs103.sh run`; a run is sent again only when its status
#     changes (stamp 1.0/runs/mlml_<server>/<run>/.cs103_sent on the Mac).
#  5. Session records of every 1.1_M* run into 1.0/runs_hosts/ as before (now sessions/*/result.json, not only m1*), and a
#     line per running run with minutes since its last progress.
#  No early stop on "nothing running": jobs still waiting in the Slurm queue look like nothing running (1.1_MRS_lora_tp, drl,
#  fu waited 13:46-14:23 with no run folder). Stop: touch 1.0/ops/m13/flags/hostsync2_stop. At most 84 rounds (14 h).
#  Log: 1.0/ops/m13/hostsync2.log (not in git).
#  usage: nohup bash 1.0/ops/m13/hostsync2.sh >> 1.0/ops/m13/hostsync2.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
STOP=1.0/ops/m13/flags/hostsync2_stop
export COPYFILE_DISABLE=1
LIST='for f in 1.0/runs/1.1_M*/status.json; do [ -f "$f" ] || continue; s=$(grep -o "\"state\": \"[a-z_]*\"" "$f" | head -1 | cut -d"\"" -f4); u=$(grep -o "\"updated_at\": \"[^\"]*\"" "$f" | head -1 | cut -d"\"" -f4); echo "RUN $(basename $(dirname "$f")) $s $u"; done'
key_of() { local f=$1/status.json; [ -f "$f" ] || return 0
  echo "$(grep -o '"state": "[a-z_]*"' "$f" | head -1 | cut -d'"' -f4) $(grep -o '"updated_at": "[^"]*"' "$f" | head -1 | cut -d'"' -f4)"; }
for i in $(seq 84); do
  [ -f "$STOP" ] && { echo "$(TZ=Asia/Seoul date '+%m-%d %H:%M:%S') stop flag $STOP: stop"; break; }
  echo "=== $(TZ=Asia/Seoul date '+%m-%d %H:%M:%S')"
  python3 -c "import sys; sys.path.insert(0, '1.0/ops'); import watch; o = watch.hosts(); print('hosts', {k: (len(v.get('jobs', [])) if isinstance(v, dict) else v) for k, v in o.items()})" 2>&1 | tail -2
  for s in bengio hinton; do
    lst=$(scripts/mlml.sh $s run "$LIST" 2>/dev/null | grep '^RUN ')
    np=0; nr=0
    while read -r _ r st up; do
      [ -n "$r" ] || continue
      [ "$st" = running ] && nr=$((nr + 1))
      if [ "$(key_of 1.0/runs/mlml_$s/$r)" != "$st $up" ]; then
        scripts/mlml.sh $s pull10 "$r" >/dev/null 2>&1 < /dev/null && np=$((np + 1)) || echo "  pull10 $s $r FAILED"
      fi
    done <<< "$lst"
    echo "  $s: $(printf '%s\n' "$lst" | grep -c '^RUN ') 1.1_M runs, $nr running, $np pulled to 1.0/runs/mlml_$s/"
    # to cs103 1.0/runs/mlml/<run>/: the runs whose status changed since they were last sent
    [ -d 1.0/runs/mlml_$s ] || continue
    fl=$(mktemp "${TMPDIR:-/tmp}/hostsync2_files.XXXXXX"); sent=""
    for d in 1.0/runs/mlml_$s/1.1_M*/; do
      d=${d%/}; r=$(basename "$d"); k=$(key_of "$d"); [ -n "$k" ] || continue
      [ "$(cat "$d/.cs103_sent" 2>/dev/null)" = "$k" ] && continue
      ( cd 1.0/runs/mlml_$s && for f in status.json progress.json manifest.json config.yaml; do [ -f "$r/$f" ] && echo "$r/$f"; done
        ls "$r"/sessions/*/result.json 2>/dev/null
        case "$r" in 1.1_MRS_*|1.1_MFRESH2_*) ls "$r"/sessions/*/edits.npz 2>/dev/null ;; esac ) >> "$fl"
      sent="$sent $r"
    done
    if [ -n "$sent" ]; then
      out=$(tar --no-xattrs --no-mac-metadata -cf - -C 1.0/runs/mlml_$s -T "$fl" | scripts/cs103.sh run 'mkdir -p 1.0/runs/mlml && tar --warning=no-unknown-keyword -xf - -C 1.0/runs/mlml && echo CS103_UPLOAD_OK' 2>&1)
      if echo "$out" | grep -q CS103_UPLOAD_OK; then
        for r in $sent; do key_of 1.0/runs/mlml_$s/$r > 1.0/runs/mlml_$s/$r/.cs103_sent; done
        echo "  cs103 1.0/runs/mlml/: sent $(echo $sent | wc -w | tr -d ' ') runs ($(wc -l < "$fl" | tr -d ' ') files):$(echo $sent | tr ' ' '\n' | grep -E '^1\.1_M(RS|FRESH2)_' | tr '\n' ' ' | sed 's/^/ /')"
      else
        echo "  cs103 upload FAILED: $(echo "$out" | tail -1)"
      fi
    fi
    rm -f "$fl"
  done
  mkdir -p 1.0/runs_hosts
  scripts/mlml.sh bengio run 'cd 1.0/runs && ls -d 1.1_M* >/dev/null 2>&1 && tar cf - $(ls 1.1_M*/progress.json 1.1_M*/status.json 1.1_M*/sessions/*/result.json 1.1_M*/sessions/*/manifest.json 2>/dev/null)' 2>/dev/null | tar xf - -C 1.0/runs_hosts 2>/dev/null
  echo "  session records in runs_hosts: $(ls 1.0/runs_hosts/1.1_M*/sessions/*/result.json 2>/dev/null | wc -l | tr -d ' ')"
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
  for t in $(seq 60); do [ -f "$STOP" ] && break; sleep 10; done
done
echo "$(TZ=Asia/Seoul date '+%m-%d %H:%M:%S') hostsync2 ended"
