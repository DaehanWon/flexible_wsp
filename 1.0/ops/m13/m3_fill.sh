#!/bin/bash
# main 12-02 05:3x (direction review 05:2x: "2B + write_rule vs 120b + the 1.0 tool" mixes the tool with the editor size; the
# objective needs the SAME tool for the large editor). When both M3 drivers have ended and GPU3 and GPU4 are free:
#   gpt-oss-120b + write_rule on the same 32 pairs (the 2B pairs of 1.0_B), experiment 1.1_M3_e120,
#   run ids 1.1_M3e120_gpt-oss-120b_*, bg name 1.1_M3e120_driver (go.sh's R gate looks for 1.1_M3_driver*: not held).
#   The 120b server takes 80.3 GiB (editors.yaml 0.82), so it gets GPU4 alone and the sessions (2 x 33 GiB) run on GPU3.
# Code under 1.0/tools is unchanged (frozen): only m3_driver.py arguments. Smoke gate: the driver runs its smokes and waits
# for tmp/ops_agent/m3_smoke_ok_e120 on cs103, written by main after reading them.
# A card E3-나 holds (cf1/cf2 or its smoke running) is not free: the launch waits for it.
# main 12-02 08:4x (independent review 08:4x: the range map is the main answer): GPU1 and GPU3 go to the CounterFact range map
# first; the 120b server takes GPU4 when M3 driver a has ended, and the sessions the first of GPU3 / GPU1 that is free again.
# R (go.sh, GPU1) is deferred (go.sh stopped 08:4x): its 4 CounterFact families are in the range map with the 1.0 tool-only arm.
# (The 0.8B filler of 05:0x is no longer started by this script: the 120b run takes both cards. It stays pre-registered as an
# exploratory run for a card that is idle later.)
#   nohup bash 1.0/ops/m13/m3_fill.sh >> 1.0/ops/m13/m3_fill.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
G1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
G4=GPU-6c3df329-6760-6320-4613-e6a25973be69
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
G4=GPU-6c3df329-6760-6320-4613-e6a25973be69
ts() { TZ=Asia/Seoul date +%T; }
read -r H C < 1.0/ops/m13/cs103_code.txt
for t in $(seq 288); do
  o=$(scripts/cs103.sh gpus 2>/dev/null)
  if [ -n "$o" ] && ! echo "$o" | grep -q -E "RUNNING (1.1_M3_driver_a|1.1_M3_driver_b) " \
     && ! echo "$o" | grep -q "RUNNING 1.1_M1v4_cf" \
     && [ "$(scripts/cs103.sh run "ls 1.0/runs | grep -c '^1.1_M3_server_qwen3.5-2b_[ab]'" 2>/dev/null | tail -1)" -ge 2 ]; then
    u1=$(echo "$o" | awk -F', *' '$1 == 1 {print $2+0}'); u3=$(echo "$o" | awk -F', *' '$1 == 3 {print $2+0}')
    u4=$(echo "$o" | awk -F', *' '$1 == 4 {print $2+0}')
    GS=""; [ "${u3:-99999}" -lt 3072 ] && GS=$G3; [ -z "$GS" ] && [ "${u1:-99999}" -lt 3072 ] && GS=$G1
    if [ "${u4:-99999}" -lt 3072 ] && [ -n "$GS" ]; then
      [ "$(scripts/cs103.sh run ".venv/bin/python 1.0/tools/run.py --code-hash" 2>/dev/null | tail -1)" = "$C" ] \
        || { echo "$(ts) ALERT cs103 code hash is not $C: not starting"; exit 4; }
      scripts/cs103.sh run "cat > tmp/ops_agent/m3_driver_e120.py" < 1.0/ops/m13/m3_driver.py >/dev/null 2>&1
      scripts/cs103.sh bg 1.1_M3e120_driver ".venv/bin/python tmp/ops_agent/m3_driver_e120.py --uuid $GS --server-uuid $G4 --tag e120 --editor gpt-oss-120b --pairs-editor qwen3.5-2b --experiment 1.1_M3_e120 --run-prefix 1.1_M3e120 --smoke-prefix 1.1_M3e120smoke_ --max 2 --commit $H --code $C" 2>&1 | tail -1
      echo "$(ts) 120b + write_rule driver started (server GPU4, sessions $GS)"
      exit 0
    fi
  fi
  sleep 300
done
echo "$(ts) ALERT 24 h passed: the 120b + write_rule run did not start"
