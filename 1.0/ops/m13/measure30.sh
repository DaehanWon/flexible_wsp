#!/bin/bash
# ops agent (12-02 01:xx, main: measure cs103 GPU1-4, MLML and GB10 every 30 min until 09:00; read only): each round =
# round.sh (cs103 10 x 30 s, main_12 counts, host-sync block, watcher line -> records/ops + audit) and one more records
# line with MLML (each job's newest [mem] line, no queue access) and GB10 (GPU use, temperature, memory).
# usage: nohup bash 1.0/ops/m13/measure30.sh >> 1.0/ops/m13/measure30.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
while :; do
  h=$(TZ=Asia/Seoul date +%H%M); [ "$h" -ge 0900 ] && [ "$h" -lt 1200 ] && break
  bash 1.0/ops/m13/round.sh 0
  M=$(scripts/mlml.sh bengio memlines 2>/dev/null | grep -E "^(1\.1_M1|1\.0_A_main_ife_all)" | awk -F"\t" "{print \$1, \$4}" | cut -c1-110 | tr "\n" ";")
  P=$(scripts/penguin.sh run 'nvidia-smi --query-gpu=utilization.gpu,temperature.gpu --format=csv,noheader; free -g | awk "/Mem:/{print \"mem used \" \$3 \"/\" \$2 \" GiB\"}"' 2>/dev/null | tr '\n' ' ')
  echo "- $(TZ=Asia/Seoul date '+%H:%M') 30분 실측 호스트: MLML(작업별 마지막 [mem] 줄) ${M:-읽기 실패}. GB10(사용률, 온도, 메모리) ${P:-읽기 실패}." >> records/ops/2026-12-01.md
  echo "$(TZ=Asia/Seoul date '+%H:%M') measured"
  sleep 1500
done
