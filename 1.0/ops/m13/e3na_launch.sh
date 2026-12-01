#!/bin/bash
# main 12-02 03:1x (plan records/results/2026-12-02_0220_실험_목록과_GPU_계획.md 4차, E3-나; started only after the plan's
# independent review approves): v4 on the 8 CounterFact P131 pairs of M3 (cs103 only: source_hosts), with NO push - the code
# the boundary push left on cs103 (commit and hash read from go.log, checked on the server before every launch).
# Review 3 items 3-4: never next to a running M3 driver (its free-memory count only subtracts its own sessions), so E3-나 waits
# until one M3 driver has ended and its card (GPU4 = driver a, GPU3 = driver b) holds < 3 GiB; then
#   smoke (n=2, run id 1.1_M1v4_cf_smoke) -> main reads it and writes 1.0/ops/m13/flags/e3na_smoke_ok -> two processes
#   1.1_M1v4_cf1 (pairs 2:0 5:1 6:2 10:3) and 1.1_M1v4_cf2 (11:4 15:5 16:6 17:7) on that card (2 x 29.7 GiB measured v4 peak).
# The names start with 1.1_M1v4_cf, which go.sh's R gate waits for (R's launch10 pushes the Mac tree).
#   nohup bash 1.0/ops/m13/e3na_launch.sh >> 1.0/ops/m13/e3na_launch.log 2>&1 &
cd /Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP || exit 1
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
G4=GPU-6c3df329-6760-6320-4613-e6a25973be69
G1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
FLAGS=1.0/ops/m13/flags; mkdir -p "$FLAGS"
ts() { TZ=Asia/Seoul date +%T; }
# main 12-02 03:3x: after the M3 tool-description fix the code on cs103 is no longer the boundary push; the commit and hash
# of the last push are in 1.0/ops/m13/cs103_code.txt ("<commit> <hash>"), else the boundary line of go.log
if [ -s 1.0/ops/m13/cs103_code.txt ]; then
  read -r H C < 1.0/ops/m13/cs103_code.txt
else
  line=$(grep "3 code pushed to cs103 (commit" 1.0/ops/m13/go.log | tail -1)
  H=$(echo "$line" | sed -n 's/.*(commit \([0-9a-f]*\), hash \([0-9a-f]*\)).*/\1/p')
  C=$(echo "$line" | sed -n 's/.*(commit \([0-9a-f]*\), hash \([0-9a-f]*\)).*/\2/p')
fi
[ ${#H} = 40 ] && [ ${#C} = 64 ] || { echo "$(ts) no boundary commit/hash in go.log: stop"; exit 2; }
echo "$(ts) cs103 code: commit $H hash $C"
server_hash_ok() { [ "$(scripts/cs103.sh run ".venv/bin/python 1.0/tools/run.py --code-hash" 2>/dev/null | tail -1)" = "$C" ]; }
used_mib() {  # $1 = physical index (3 or 4): memory.used in MiB, or 99999 when unreadable
  local v; v=$(scripts/cs103.sh gpus 2>/dev/null | awk -F', *' -v i="$1" '$1 == i {print $2+0}' | head -1)
  echo "${v:-99999}"
}
running() { scripts/cs103.sh gpus 2>/dev/null | grep -q "RUNNING $1 "; }
bg_run() {  # $1 bg name, $2 card UUID, $3 run.py arguments after the common ones
  CS103_DEVICES=$2 scripts/cs103.sh bg "$1" ".venv/bin/python 1.0/tools/run.py --git-commit $H --expect-code-hash $C --gpus $2 $3"
}
COMMON="--job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep"
# 1. a card freed by an M3 driver (5-min steps, up to 12 h)
G=""; IDX=""
for t in $(seq 288); do      # review 4 item 7: up to 24 h (driver a has not started yet; each driver waits for its flag)
  for pair in "a $G4 4" "b $G3 3"; do
    set -- $pair
    if ! running "1.1_M3_driver_$1" && [ "$(scripts/cs103.sh run "ls 1.0/runs | grep -c '^1.1_M3_server_qwen3.5-2b_$1'" 2>/dev/null | tail -1)" != 0 ] \
       && [ "$(used_mib "$3")" -lt 3072 ]; then G=$2; IDX=$3; break; fi
  done
  # review 5 (03:4x): GPU1 once main_13 has ended (its wrapper is gone, its manifest exists, R has not started there, < 3 GiB):
  # main_13 is expected to end hours before the M3 drivers, and go.sh holds R while a 1.1_M1v4_cf* job runs
  if [ -z "$G" ] && ! running 1.0_BC_main_13 && ! running 1.0_A_main_cf6_R \
     && [ "$(scripts/cs103.sh run "test -e 1.0/runs/1.0_BC_main_13/manifest.json && echo YES" 2>/dev/null | tail -1)" = YES ] \
     && [ "$(used_mib 1)" -lt 3072 ]; then G=$G1; IDX=1; fi
  [ -n "$G" ] && break
  sleep 300
done
[ -n "$G" ] || { echo "$(ts) ALERT no M3 card freed in 24 h: E3-나 not started, report"; exit 3; }
echo "$(ts) card index $IDX ($G) is free (its M3 driver, or main_13 on GPU1, ended)"
# 2. smoke n=2 (p.md §4.4)
server_hash_ok || { echo "$(ts) ALERT cs103 code hash is not $C (the freeze was broken): stop, report"; exit 4; }
bg_run 1.1_M1v4_cf_smoke "$G" "--run-id 1.1_M1v4_cf_smoke --smoke $COMMON -- --arms v4_form_ctrl --pairs counterfact_P131:2:0,counterfact_P131:5:1"
sleep 120
while running 1.1_M1v4_cf_smoke; do sleep 120; done
echo "$(ts) smoke ended; waiting for $FLAGS/e3na_smoke_ok (main reads the two records first)"
for t in $(seq 360); do [ -f "$FLAGS/e3na_smoke_ok" ] && break; sleep 120; done
[ -f "$FLAGS/e3na_smoke_ok" ] || { echo "$(ts) no smoke OK flag in 12 h: stop"; exit 5; }
# 3. the 8 pairs as two processes on the same card
server_hash_ok || { echo "$(ts) ALERT cs103 code hash is not $C: stop, report"; exit 4; }
[ "$(used_mib "$IDX")" -lt 3072 ] || { echo "$(ts) ALERT card $IDX is no longer free ($(used_mib "$IDX") MiB): stop, report"; exit 6; }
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
