#!/bin/bash
# 12-04 15:3x: opens v9nLg_cfp_ok when the 13 1.1_V9NL412G_* main runs are all state ok, and fstackg_ok when
# 1.1_V9NL412G_F1..F9 are all ok (sessions ok, gate keys present). Reads cs103 only. Stop: flags/ge_gate_watch3_stop
cd "$(dirname "$0")/../../.." || exit 1
chk() {
  timeout 150 ssh -o BatchMode=yes -o ConnectTimeout=25 cs103 "cd /data/daehan/Flexible_WSP/1.0/runs && /data/daehan/Flexible_WSP/.venv/bin/python -c \"
import json,glob,numpy as np
ok=bad=n=nk=ns=0; runs='$1'.split()
for r in runs:
  try: st=json.load(open(r+'/status.json')).get('state')
  except Exception: st='none'
  ok+= st=='ok'; bad+= st in ('failed','killed')
  for f in glob.glob(r+'/sessions/*/result.json'):
    ns+=1; n+= json.load(open(f)).get('status')=='ok'
  for e in glob.glob(r+'/sessions/*/edits.npz'): nk+= any('_k_L' in k for k in np.load(e).files)
print(ok,len(runs),n,ns,nk,bad)
\"" 2>/dev/null | tail -1
}
F="1.1_V9NL412G_F1 1.1_V9NL412G_F2 1.1_V9NL412G_F3 1.1_V9NL412G_F4 1.1_V9NL412G_F5 1.1_V9NL412G_F6 1.1_V9NL412G_F7 1.1_V9NL412G_F8 1.1_V9NL412G_F9"
ALL="1.1_V9NL412G_cf1 1.1_V9NL412G_cf2 1.1_V9NL412G_ae1 1.1_V9NL412G_ae2 $F"
open_flag() {
  touch 1.0/ops/m13/flags/$1
  for i in 1 2 3 4 5; do
    git add 1.0/ops/m13/flags/$1 && git commit -q -m "1.1 $2, 문 $1 엶

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- 1.0/ops/m13/flags/$1 && git pull -q --rebase --autostash origin main && git push -q origin HEAD:main && break
    sleep $((i*7))
  done
  echo "$(TZ=Asia/Seoul date +%H:%M) opened $1"
}
echo "$(TZ=Asia/Seoul date +%H:%M) ge_gate_watch3 start"
for round in $(seq 1 300); do
  [ -f 1.0/ops/m13/flags/ge_gate_watch3_stop ] && exit 0
  if [ ! -f 1.0/ops/m13/flags/fstackg_ok ]; then
    set -- $(chk "$F"); echo "$(TZ=Asia/Seoul date +%H:%M) F: ok=$1/$2 sess_ok=$3/$4 keys=$5 bad=$6"
    if [ "${6:-0}" = 0 ] && [ "${1:-0}" = "${2:-x}" ] && [ "${3:-0}" = "${4:-x}" ] && [ "${5:-0}" = "${4:-x}" ]; then open_flag fstackg_ok "v9nLgate F1~F9 ok(세션 $3, 게이트 키 $5)"; fi
  fi
  if [ ! -f 1.0/ops/m13/flags/v9nLg_cfp_ok ]; then
    set -- $(chk "$ALL"); echo "$(TZ=Asia/Seoul date +%H:%M) ALL: ok=$1/$2 sess_ok=$3/$4 keys=$5 bad=$6"
    if [ "${6:-0}" = 0 ] && [ "${1:-0}" = "${2:-x}" ] && [ "${3:-0}" = "${4:-x}" ]; then open_flag v9nLg_cfp_ok "v9nLgate 본 실행 13줄 ok(세션 $3)"; fi
  fi
  [ -f 1.0/ops/m13/flags/fstackg_ok ] && [ -f 1.0/ops/m13/flags/v9nLg_cfp_ok ] && { echo all open; exit 0; }
  sleep 180
done
