#!/bin/bash
# main (12-02 00:5x, p.md §4.4 "판마다 n=2로 끝까지 한 번 돌린다"): replaces m1v4_launch.sh, which would have sent the v4
# main run with no smoke run first. Every MLML submission goes through scripts/mlml.sh pyn (refuses over 4 of our cards).
#   1. 1.1_M1v4_smoke (run.py --smoke; run_1_1_auto runs the first 2 pairs of the list) on the first free MLML card;
#   2. waits for main's flag 1.0/ops/m13/v4_smoke_ok, written only after main read the smoke records (keys, status,
#      peak memory, outputs);
#   3. 1.1_M1v4_a (all 19 pairs) on the next free card; 4. starts the IFEval merge loop again (the 1.0 validation job
#      that waited for v4). Retries every 2 min; at most 10 h per step.
# usage: nohup bash 1.0/ops/m13/m1v4_launch2.sh >> 1.0/ops/m13/m1v4_launch.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
PAIRS="ifeval_json_format:4:4,output_code_remapping:14:5,output_code_remapping:5:2,ifeval_json_format:1:1,output_code_remapping:8:1,output_code_remapping:3:7,ifeval_english_lowercase:0:0,structured_response_default:6:0,output_code_remapping:9:0,output_code_remapping:0:3,output_code_remapping:11:4,ifeval_json_format:2:2,ifeval_json_format:3:3,ifeval_json_format:7:7,structured_response_default:9:1,structured_response_default:21:2,ifeval_english_lowercase:1:1,ifeval_english_lowercase:2:2,ifeval_english_lowercase:3:3"
submit() {   # $1 run id, $2 extra run.py flag ("" or --smoke)
  local spec out t
  spec=$(mktemp "${TMPDIR:?}/m1v4_spec.XXXXXX")
  echo "--mem 64G --time 12:00:00 --cpus 8 -- --run-id $1 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep $2 -- --arms v4_form_ctrl --pairs $PAIRS" > "$spec"
  for t in $(seq 300); do
    if scripts/mlml.sh bengio run "test -e 1.0/runs/$1/manifest.json" 2>/dev/null; then echo "$(TZ=Asia/Seoul date +%T) $1 already exists"; return 0; fi
    out=$(scripts/mlml.sh bengio pyn "$spec" 2>&1)
    if echo "$out" | grep -q "job(s) submitted"; then echo "$out" | tail -3; echo "$(TZ=Asia/Seoul date +%T) $1 submitted"; return 0; fi
    echo "$(TZ=Asia/Seoul date +%T) $1 waiting for a free MLML card: $(echo "$out" | tail -1)"
    sleep 120
  done
  return 1
}
submit 1.1_M1v4_smoke --smoke || exit 1
for t in $(seq 600); do [ -e 1.0/ops/m13/v4_smoke_ok ] && break; sleep 60; done
[ -e 1.0/ops/m13/v4_smoke_ok ] || { echo "$(TZ=Asia/Seoul date +%T) no smoke OK flag after 10 h; stop"; exit 1; }
echo "$(TZ=Asia/Seoul date +%T) smoke OK flag seen"
submit 1.1_M1v4_a "" || exit 1
nohup bash 1.0/ops/m13/ife_merge.sh >> 1.0/ops/m13/ife_merge.log 2>&1 < /dev/null &
echo "$(TZ=Asia/Seoul date +%T) ife_merge restarted (PID $!)"
