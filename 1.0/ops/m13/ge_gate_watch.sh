#!/bin/bash
# 12-04 15:0x: opens each evaluation gate (ge_*_ok) of the 14:5x completeness batch when that set's training runs are all
# state ok with the expected ok sessions (and gate keys for gated arms). Reads cs103 only; writes one flag file per set
# and commits it. Ends when every flag exists. Stop: touch 1.0/ops/m13/flags/ge_gate_watch_stop
cd "$(dirname "$0")/../../.." || exit 1
T="ocr tp drl fu iec ikw inc iqt ide itl"
check() {  # $1 = space-separated run prefixes (without _<task>); prints "ok_runs n_runs sessions_ok gate_keys bad"
  timeout 150 ssh -o BatchMode=yes -o ConnectTimeout=25 cs103 "cd /data/daehan/Flexible_WSP/1.0/runs && /data/daehan/Flexible_WSP/.venv/bin/python -c \"
import json,glob,numpy as np
ok=nr=n=keys=bad=0
for p in '$1'.split():
  for t in '$T'.split():
    r=p+'_'+t; nr+=1
    try: st=json.load(open(r+'/status.json')).get('state')
    except Exception: st='none'
    ok+= st=='ok'; bad+= st in ('failed','killed')
    for f in glob.glob(r+'/sessions/*/result.json'): n+= json.load(open(f)).get('status')=='ok'
    if 'v9gate' in p:
      for e in glob.glob(r+'/sessions/*/edits.npz'): keys+= any('_k_L' in k for k in np.load(e).files)
print(ok,nr,n,keys,bad)
\"" 2>/dev/null | tail -1
}
SETS=(
 "ge_lora5e4_ok|1.1_RS_lora5e4|38|0"
 "ge_lora1e4_ok|1.1_RS_lora1e4|38|0"
 "ge_v9s4_ok|1.1_RS_v9_s4|19|0"
 "ge_v9s5_ok|1.1_RS_v9_s5|19|0"
 "ge_lmkls3_ok|1.1_RS_v9lmkl_s3|19|0"
 "ge_lmkls4_ok|1.1_RS_v9lmkl_s4|19|0"
 "ge_lmkls5_ok|1.1_RS_v9lmkl_s5|19|0"
 "ge_s6_ok|1.1_RS_v9gate_s6 1.1_RS_v9gate_cheap_s6 1.1_RS_lora2e4_s6|76|38"
 "ge_s7_ok|1.1_RS_v9gate_s7 1.1_RS_v9gate_cheap_s7 1.1_RS_lora2e4_s7|76|38"
 "ge_s8_ok|1.1_RS_v9gate_s8 1.1_RS_v9gate_cheap_s8 1.1_RS_lora2e4_s8|76|38"
)
echo "$(TZ=Asia/Seoul date +%H:%M) ge_gate_watch start"
for round in $(seq 1 400); do
  [ -f 1.0/ops/m13/flags/ge_gate_watch_stop ] && { echo "stop flag"; exit 0; }
  left=0
  for s in "${SETS[@]}"; do
    IFS='|' read -r flag runs nsess nkeys <<< "$s"
    [ -f 1.0/ops/m13/flags/$flag ] && continue
    left=$((left+1))
    set -- $(check "$runs"); ok=${1:-0}; nr=${2:-1}; n=${3:-0}; keys=${4:-0}; bad=${5:-0}
    [ "$bad" -gt 0 ] && { echo "$(TZ=Asia/Seoul date +%H:%M) $flag: failed/killed run in $runs, not opening"; continue; }
    if [ "$ok" = "$nr" ] && [ "$n" = "$nsess" ] && [ "$keys" = "$nkeys" ]; then
      touch 1.0/ops/m13/flags/$flag
      for i in 1 2 3 4 5; do
        git add 1.0/ops/m13/flags/$flag && git commit -q -m "1.1 완결성 묶음: $runs 학습 ok($n세션, 게이트 키 $keys), 평가 문 $flag 엶

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- 1.0/ops/m13/flags/$flag && git pull -q --rebase --autostash origin main && git push -q origin HEAD:main && break
        sleep $((i*7))
      done
      echo "$(TZ=Asia/Seoul date +%H:%M) opened $flag ($ok/$nr runs, $n sessions, $keys keys)"
    fi
  done
  [ "$left" = 0 ] && { echo "$(TZ=Asia/Seoul date +%H:%M) all gates open"; exit 0; }
  sleep 150
done
