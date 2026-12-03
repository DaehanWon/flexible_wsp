#!/bin/bash
# main 12-02 03:1x (plan records/results/2026-12-02_0220_실험_목록과_GPU_계획.md, E3-나): v4 on the 8 CounterFact P131 pairs of
# M3 (cs103 only: source_hosts), with NO push - the code now on cs103 (commit and hash from 1.0/ops/m13/cs103_code.txt,
# checked on the server before every launch).
# 12-02 05:0x (independent review 04:5x, items 2 and 4):
#   smoke (n=2, one process, ~30 GiB, ~35 min) on GPU2 NOW while the 1.0_A D run is in its first stage: there every episode
#   group is one session and run_1_0_A spawns a second worker only after the first one finished its first session, so D
#   holds one session (~30 GiB) at a time and smoke + D stay ~62 GiB <= 86. D's later stage can hold two sessions and D reads
#   the raw memory.free, so nothing of ours stays on GPU2 after the smoke. If D has left its first stage, the smoke waits for
#   a free card like the main run.
#   main: two processes 1.1_M1v4_cf1 / cf2 on a free card = a card an M3 driver has left (GPU4 = driver a, GPU3 = driver b)
#   or GPU1 after main_13 ended, < 3 GiB used. If the card is taken by the time main may start, it waits for the next free
#   card instead of stopping.
# The names start with 1.1_M1v4_cf, which go.sh's R gate waits for.
#   nohup bash 1.0/ops/m13/e3na_launch.sh >> 1.0/ops/m13/e3na_launch.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
G1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
G2=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
G4=GPU-6c3df329-6760-6320-4613-e6a25973be69
FLAGS=1.0/ops/m13/flags; mkdir -p "$FLAGS"
trap 'echo "$(TZ=Asia/Seoul date +%T) e3na_launch.sh exited" >> 1.0/ops/m13/e3na_done.txt' EXIT   # review 7 item 3: m3_fill stops reserving a card
ts() { TZ=Asia/Seoul date +%T; }
read -r H C < 1.0/ops/m13/cs103_code.txt
[ ${#H} = 40 ] && [ ${#C} = 64 ] || { echo "$(ts) no commit/hash in cs103_code.txt: stop"; exit 2; }
echo "$(ts) cs103 code: commit $H hash $C"
server_hash_ok() { [ "$(scripts/cs103.sh run ".venv/bin/python 1.0/tools/run.py --code-hash" 2>/dev/null | tail -1)" = "$C" ]; }
used_mib() {  # $1 = physical index: memory.used in MiB, or 99999 when unreadable
  local v; v=$(scripts/cs103.sh gpus 2>/dev/null | awk -F', *' -v i="$1" '$1 == i {print $2+0}' | head -1)
  echo "${v:-99999}"
}
running() { scripts/cs103.sh gpus 2>/dev/null | grep -q "RUNNING $1 "; }
bg_run() {  # $1 bg name, $2 card UUID, $3 run.py arguments after the common ones
  CS103_DEVICES=$2 scripts/cs103.sh bg "$1" ".venv/bin/python 1.0/tools/run.py --git-commit $H --expect-code-hash $C --gpus $2 $3"
}
d_stage() { scripts/cs103.sh run "python3 -c \"import json; print(json.load(open('1.0/runs/1.0_A_main_cf6_D/progress.json')).get('stage'))\"" 2>/dev/null | tail -1; }
d_left() { scripts/cs103.sh run "python3 -c \"import json; d=json.load(open('1.0/runs/1.0_A_main_cf6_D/progress.json')); print((d.get('n') or 0) - (d.get('k') or 0))\"" 2>/dev/null | tail -1; }
free_card() {  # sets G, IDX to a free card, or leaves them empty
  G=""; IDX=""
  for pair in "a $G4 4" "b $G3 3"; do
    set -- $pair
    if ! running "1.1_M3_driver_$1" && [ "$(scripts/cs103.sh run "ls 1.0/runs | grep -c '^1.1_M3_server_qwen3.5-2b_$1'" 2>/dev/null | tail -1)" != 0 ] \
       && [ "$(used_mib "$3")" -lt 3072 ]; then G=$2; IDX=$3; return; fi
  done
  if ! running 1.0_BC_main_13 && ! running 1.0_A_main_cf6_R \
     && [ "$(scripts/cs103.sh run "test -e 1.0/runs/1.0_BC_main_13/manifest.json && echo YES" 2>/dev/null | tail -1)" = YES ] \
     && [ "$(used_mib 1)" -lt 3072 ]; then G=$G1; IDX=1; fi
}
COMMON="--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep"
# 1. smoke: GPU2 while D is in its first stage, else the first free card (5-min steps, up to 24 h)
if scripts/cs103.sh run "test -e 1.0/runs/1.1_M1v4_cf_smoke/manifest.json && echo YES" 2>/dev/null | tail -1 | grep -q YES; then
  echo "$(ts) smoke run already exists"
else
  SG=""
  for t in $(seq 288); do
    l=$(d_left); case "$l" in ''|*[!0-9]*) l=0 ;; esac
    if [ "$(d_stage)" = selection_and_main ] && [ "$l" -ge 6 ] && [ "$(used_mib 2)" -lt $((40 * 1024)) ]; then SG=$G2; break; fi
    free_card; [ -n "$G" ] && { SG=$G; break; }
    sleep 300
  done
  [ -n "$SG" ] || { echo "$(ts) ALERT no card for the smoke in 24 h"; exit 3; }
  server_hash_ok || { echo "$(ts) ALERT cs103 code hash is not $C: stop, report"; exit 4; }
  bg_run 1.1_M1v4_cf_smoke "$SG" "--run-id 1.1_M1v4_cf_smoke --smoke $COMMON -- --arms v4_form_ctrl --pairs counterfact_P131:2:0,counterfact_P131:5:1"
  echo "$(ts) smoke launched on $SG"
  sleep 120
fi
while running 1.1_M1v4_cf_smoke; do
  sleep 120
  if [ "${SG:-}" = "$G2" ] && [ "$(d_stage)" != selection_and_main ]; then   # review 7 item 1b: D left its one-session stage
    echo "$(ts) D left its first stage while the smoke runs on GPU2: stopping the smoke (ours) and running it on a free card"
    scripts/cs103.sh stop 1.1_M1v4_cf_smoke 2>&1 | tail -1
    for t in $(seq 288); do free_card; [ -n "$G" ] && break; sleep 300; done
    [ -n "$G" ] || { echo "$(ts) ALERT no free card for the smoke"; exit 3; }
    SG=$G
    bg_run 1.1_M1v4_cf_smoke2 "$SG" "--run-id 1.1_M1v4_cf_smoke2 --smoke $COMMON -- --arms v4_form_ctrl --pairs counterfact_P131:2:0,counterfact_P131:5:1"
    echo "$(ts) smoke relaunched as 1.1_M1v4_cf_smoke2 on $SG"
    sleep 120
    while running 1.1_M1v4_cf_smoke2; do sleep 120; done
    break
  fi
done
echo "$(ts) smoke ended; waiting for $FLAGS/e3na_smoke_ok (main reads the two records first)"
for t in $(seq 720); do [ -f "$FLAGS/e3na_smoke_ok" ] && break; sleep 120; done
[ -f "$FLAGS/e3na_smoke_ok" ] || { echo "$(ts) ALERT no smoke OK flag in 24 h: stop"; exit 5; }
# 2. the 8 pairs as two processes on one free card; a card taken meanwhile = wait for the next one
for t in $(seq 288); do
  free_card
  [ -n "$G" ] && [ "$(used_mib "$IDX")" -lt 3072 ] && break
  sleep 300
done
[ -n "$G" ] || { echo "$(ts) ALERT no free card for the main run in 24 h"; exit 6; }
echo "$(ts) card index $IDX ($G) is free"
echo "$G" > 1.0/ops/m13/e3na_card.txt          # m3_fill.sh leaves this card to E3-나
server_hash_ok || { echo "$(ts) ALERT cs103 code hash is not $C: stop, report"; exit 4; }
bg_run 1.1_M1v4_cf1 "$G" "--run-id 1.1_M1v4_cf1 $COMMON -- --arms v4_form_ctrl --pairs counterfact_P131:2:0,counterfact_P131:5:1,counterfact_P131:6:2,counterfact_P131:10:3"
sleep 600                         # the first process reaches its peak (model load + first teacher/train) before the second
u=$(used_mib "$IDX")
if [ "$u" -lt $((86 * 1024 - 36 * 1024)) ]; then
  bg_run 1.1_M1v4_cf2 "$G" "--run-id 1.1_M1v4_cf2 $COMMON -- --arms v4_form_ctrl --pairs counterfact_P131:11:4,counterfact_P131:15:5,counterfact_P131:16:6,counterfact_P131:17:7"
  echo "$(ts) cf1 and cf2 launched on card $IDX (used before cf2: $u MiB)"
else
  echo "$(ts) card $IDX uses $u MiB: cf2 waits for cf1"
  while running 1.1_M1v4_cf1; do sleep 300; done
  bg_run 1.1_M1v4_cf2 "$G" "--run-id 1.1_M1v4_cf2 $COMMON -- --arms v4_form_ctrl --pairs counterfact_P131:11:4,counterfact_P131:15:5,counterfact_P131:16:6,counterfact_P131:17:7"
  echo "$(ts) cf2 launched after cf1"
fi
while running 1.1_M1v4_cf1 || running 1.1_M1v4_cf2; do sleep 300; done
echo "$(ts) E3-나 main ended" | tee 1.0/ops/m13/e3na_done.txt
