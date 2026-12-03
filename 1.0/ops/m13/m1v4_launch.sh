#!/bin/bash
# ops agent (12-02 00:0x, main: 1.1 M1 v4 on the first MLML card that frees, commit 03b1877, arm v4_form_ctrl, prereg
# records/results/2026-12-01_2222_1.1_방법론_사전_계획.md "v4 사전 계획"): every 2 min try the submission (pyn refuses
# over 4 of our cards and submits nothing then; no 1.0 job is taken down), then start the IFEval merge loop again for the
# second validation job, which waited so that v4 gets the first free card. At most 10 h.
# usage: nohup bash 1.0/ops/m13/m1v4_launch.sh >> 1.0/ops/m13/m1v4_launch.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
SPEC=$(mktemp "${TMPDIR:?}/m1v4_spec.XXXXXX")
echo "--mem 64G --time 12:00:00 --cpus 8 -- --run-id 1.1_M1v4_a --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms v4_form_ctrl --pairs ifeval_json_format:4:4,output_code_remapping:3:7,ifeval_json_format:1:1,ifeval_english_lowercase:0:0,structured_response_default:6:0,output_code_remapping:9:0,output_code_remapping:0:3,output_code_remapping:5:2,output_code_remapping:8:1,output_code_remapping:14:5,output_code_remapping:11:4,structured_response_default:9:1,structured_response_default:21:2,ifeval_json_format:2:2,ifeval_json_format:3:3,ifeval_json_format:7:7,ifeval_english_lowercase:1:1,ifeval_english_lowercase:2:2,ifeval_english_lowercase:3:3" > "$SPEC"
for t in $(seq 300); do
  if scripts/mlml.sh bengio run "test -e 1.0/runs/1.1_M1v4_a/manifest.json" 2>/dev/null; then echo "$(TZ=Asia/Seoul date +%T) 1.1_M1v4_a already exists"; break; fi
  out=$(scripts/mlml.sh bengio pyn "$SPEC" 2>&1)
  if echo "$out" | grep -q "job(s) submitted"; then echo "$out" | tail -3; echo "$(TZ=Asia/Seoul date +%T) v4 submitted"; break; fi
  echo "$(TZ=Asia/Seoul date +%T) waiting for a free MLML card: $(echo "$out" | tail -1)"
  sleep 120
done
nohup bash 1.0/ops/m13/ife_merge.sh >> 1.0/ops/m13/ife_merge.log 2>&1 < /dev/null &
echo "$(TZ=Asia/Seoul date +%T) ife_merge restarted (PID $!)"
