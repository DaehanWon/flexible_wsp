#!/bin/bash
# main (12-02 02:2x, plan records/results/2026-12-02_0220_실험_목록과_GPU_계획.md, E3-가): v4 (same code as a2/b2) on the 8
# non-CounterFact pairs of the M3 pair set that the 19 v4 pairs do not cover, so H-M3c'' (M3 - v4) holds on all 32 M3
# pairs. One MLML job 1.1_M1v4_c on the first free MLML card (pyn refuses over 4 of our cards; no 1.0 job is taken down).
# The 8 CounterFact P131 pairs (E3-나) run on cs103 only (source_hosts), launched separately after the boundary.
# usage: nohup bash 1.0/ops/m13/m1v4_launch5.sh >> 1.0/ops/m13/m1v4_launch.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
C="ifeval_json_format:5:5,ifeval_json_format:0:0,ifeval_json_format:6:6,ifeval_english_lowercase:6:6,ifeval_english_lowercase:7:7,ifeval_english_lowercase:4:4,ifeval_english_lowercase:5:5,output_code_remapping:6:6"
spec=$(mktemp "${TMPDIR:?}/m1v4_spec.XXXXXX")
echo "--mem 64G --time 12:00:00 --cpus 8 -- --run-id 1.1_M1v4_c --job 1.0/tools/run_1_1_auto.py --experiment 1.1_M1 --kind sweep -- --arms v4_form_ctrl --pairs $C" > "$spec"
for t in $(seq 600); do
  if scripts/mlml.sh bengio run "test -e 1.0/runs/1.1_M1v4_c/manifest.json" 2>/dev/null; then echo "$(TZ=Asia/Seoul date +%T) 1.1_M1v4_c already exists"; exit 0; fi
  out=$(scripts/mlml.sh bengio pyn "$spec" 2>&1)
  if echo "$out" | grep -q "job(s) submitted"; then echo "$out" | tail -3; echo "$(TZ=Asia/Seoul date +%T) 1.1_M1v4_c submitted"; exit 0; fi
  echo "$(TZ=Asia/Seoul date +%T) 1.1_M1v4_c waiting for a free MLML card: $(echo "$out" | tail -1)"
  sleep 120
done
