#!/bin/bash
# DRAFT (12-04, not started): opens the GSCALE gates of the gate / LoRA arms bundle by bundle. For every bundle b in I_N20 I_N50
# II_N20 II_N50 and source s in gc lora, once gscale_ok is open (the smoke passed) and gscale_<b>_<s>_ok is not: runs
# 1.0/ops/m13/gscale_resolve.py on cs103 against the REGISTERED bundle file; when every "train" slot of source s is filled by its
# 1.1_SC_ session (ok, RTX PRO 6000, right arm / commit / lr), the resolved copy is written on cs103
# (1.1/prereg/gscale_resolved/gstack_scale_<b>.<s>.json), copied into the repo, its sha256 compared, committed, and the gate is
# opened. A failed or killed 1.1_SC_ run is reported every round and its gate stays closed (fix and re-run it first).
# Start: nohup bash 1.0/ops/m13/gscale_gate_watch.sh >> /home/penguin/Flexible_WSP/logs/gscale_gate_watch.log 2>&1 &
# Stop:  touch 1.0/ops/m13/flags/gscale_gate_watch_stop
cd "$(dirname "$0")/../../.." || exit 1
PY=/data/daehan/Flexible_WSP/.venv/bin/python
PRE=/data/daehan/Flexible_WSP/1.1/prereg
open_flag() {
  touch 1.0/ops/m13/flags/$1
  for i in 1 2 3 4 5; do
    git add 1.0/ops/m13/flags/$1 1.1/prereg/gscale_resolved/$3 && git commit -q -m "1.1 $2, 문 $1 엶

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- 1.0/ops/m13/flags/$1 1.1/prereg/gscale_resolved/$3 && \
      git pull -q --rebase --autostash origin main && git push -q origin HEAD:main && break
    sleep $((i*7))
  done
  echo "$(TZ=Asia/Seoul date +%H:%M) opened $1"
}
echo "$(TZ=Asia/Seoul date +%H:%M) gscale_gate_watch start"
mkdir -p 1.1/prereg/gscale_resolved
for round in $(seq 1 400); do
  [ -f 1.0/ops/m13/flags/gscale_gate_watch_stop ] && exit 0
  if [ ! -f 1.0/ops/m13/flags/gscale_ok ]; then
    echo "$(TZ=Asia/Seoul date +%H:%M) waiting for gscale_ok (the smoke)"; sleep 300; continue
  fi
  left=0
  for b in I_N20 II_N20 I_N50 II_N50; do
    for s in gc lora; do
      g=gscale_${b}_${s}_ok
      [ -f 1.0/ops/m13/flags/$g ] && continue
      left=$((left+1))
      f=gstack_scale_${b}.${s}.json
      res=$(timeout 200 ssh -o BatchMode=yes -o ConnectTimeout=25 cs103 \
        "cd /data/daehan/Flexible_WSP && mkdir -p $PRE/gscale_resolved && $PY -I - $PRE/gstack_scale_${b}.json $s --write $PRE/gscale_resolved/$f" \
        < 1.0/ops/m13/gscale_resolve.py 2>/dev/null | tail -1)
      echo "$(TZ=Asia/Seoul date +%H:%M) $b/$s: ${res:0:400}"
      case "$res" in *'"complete": true'*) ;; *) continue ;; esac
      want=$(echo "$res" | sed -n 's/.*"sha256_out": "\([0-9a-f]*\)".*/\1/p')
      timeout 120 ssh -o BatchMode=yes cs103 "cat $PRE/gscale_resolved/$f" > 1.1/prereg/gscale_resolved/$f.tmp 2>/dev/null
      got=$(sha256sum 1.1/prereg/gscale_resolved/$f.tmp | cut -d' ' -f1)
      if [ -n "$want" ] && [ "$got" = "$want" ]; then
        mv 1.1/prereg/gscale_resolved/$f.tmp 1.1/prereg/gscale_resolved/$f
        n=$(echo "$res" | sed -n 's/.*"filled": \([0-9]*\).*/\1/p')
        open_flag $g "GSCALE $b $s 학습 세션 ${n}개 다 참, 묶음 사본 $f(sha256 ${got:0:12})" $f
      else
        echo "$(TZ=Asia/Seoul date +%H:%M) $b/$s: copy sha256 ${got:0:12} != ${want:0:12}, gate stays closed"
        rm -f 1.1/prereg/gscale_resolved/$f.tmp
      fi
    done
  done
  [ "$left" = 0 ] && { echo "all GSCALE gates open"; exit 0; }
  sleep 300
done
