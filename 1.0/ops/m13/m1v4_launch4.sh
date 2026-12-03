#!/bin/bash
# main (12-02 02:0x): the v4 main run again with the fixed question generation (rule sentence out of the generation
# prompt, wider parser), same two disjoint halves as m1v4_launch3.sh, run ids 1.1_M1v4_a2 / 1.1_M1v4_b2. The cancelled
# 1.1_M1v4_a / _b are left out of every analysis (1_1_M1.ipynb EXCLUDED_RUNS). Submissions through scripts/mlml.sh pyn.
# usage: nohup bash 1.0/ops/m13/m1v4_launch4.sh >> 1.0/ops/m13/m1v4_launch.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
A="ifeval_json_format:4:4,output_code_remapping:5:2,output_code_remapping:8:1,ifeval_english_lowercase:0:0,output_code_remapping:9:0,output_code_remapping:11:4,ifeval_json_format:3:3,structured_response_default:9:1,ifeval_english_lowercase:1:1,ifeval_english_lowercase:3:3"
B="output_code_remapping:14:5,ifeval_json_format:1:1,output_code_remapping:3:7,structured_response_default:6:0,output_code_remapping:0:3,ifeval_json_format:2:2,ifeval_json_format:7:7,structured_response_default:21:2,ifeval_english_lowercase:2:2"
submit() {
  local spec out t
  spec=$(mktemp "${TMPDIR:?}/m1v4_spec.XXXXXX")
  echo "--mem 64G --time 12:00:00 --cpus 8 -- --run-id $1 --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms v4_form_ctrl --pairs $2" > "$spec"
  for t in $(seq 300); do
    if scripts/mlml.sh bengio run "test -e 1.0/runs/$1/manifest.json" 2>/dev/null; then echo "$(TZ=Asia/Seoul date +%T) $1 already exists"; return 0; fi
    out=$(scripts/mlml.sh bengio pyn "$spec" 2>&1)
    if echo "$out" | grep -q "job(s) submitted"; then echo "$out" | tail -3; echo "$(TZ=Asia/Seoul date +%T) $1 submitted"; return 0; fi
    echo "$(TZ=Asia/Seoul date +%T) $1 waiting for a free MLML card: $(echo "$out" | tail -1)"
    sleep 60
  done
  return 1
}
submit 1.1_M1v4_a2 "$A"
submit 1.1_M1v4_b2 "$B"
