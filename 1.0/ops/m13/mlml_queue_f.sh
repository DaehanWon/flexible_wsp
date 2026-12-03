#!/bin/bash
# main 12-02 05:4x: ONE MLML queue for every 1.1 job (replaces mlml_queue_e.sh, which is stopped first). Two code versions are
# in use, each pinned to a commit of its own worktree, and one script submits them one at a time, so a job's code push and
# its start are never crossed by another submission:
#   E = ../Flexible_WSP_e6e7 @ dd4554d  (v4, v4l, v4x, v5, v6: the arms whose smokes ran on this commit)
#   M = ../Flexible_WSP_m3p  @ 995b264  (v7_auto, v7x_auto, tool_only_ref on every family: the range map and the M3p control)
# Order = priority (records/results/2026-12-02_0515_지금_실험_목록.md, theo's two axes: range and cost):
#   [v7_smoke_ok] range map on the 9 families never used for design, then v7 on the M3 pairs (the 4 design families)
#   -> v4l / v4x mains (cost of v4) -> v5 mains -> [e8_smoke_ok] v6 mains. A job whose flag is missing is passed over, so
#   v4l / v4x fill the MLML cards until the flag exists. The v7 smokes run on cs103 GPU2 from the separate code folder
#   code/m3p_a827dab (same commit and code hash e5304625...; 05:5x: GB10 is full by its live limits, MLML 4/4 until ~07).
# 06:4x (independent review: the smokes gate 13 families, and v4l / v4x / v5 are self-comparisons of older versions that the
# cut v7x now covers): the v7x and the structured / lowercase smokes take the next MLML seats; v4l_b, v4x_a, v5 wait for the
# flag old_mains_ok, written after every range-map and v7 job is submitted.
# 10:5x: 1.1_M1v7_sr moved to cs103 GPU4 (idle after M3 ended, before e120 takes it): removed here.
# 13:1x (self-review: old-version self-comparisons add little to the objective): v5_b, v6_a, v6_b removed (v5_a ran).
# 13:3x: v8 code now cb82395 (--rule-source description); smokes D2, D3 = v8 with the whole task description on the
# families where the first sentence lacks the deciding requirement.
# 13:2x: the final check's non-CounterFact jobs moved to cs103 (fc_cs103.sh, first in its order).
# Every v7 main job runs three arms on the same pairs: v7_auto (the procedure), v7x_auto (the same procedure with the cost
# cuts) and tool_only_ref (the existing tool), so range and cost are read from one job on one card type.
# One job per pyn call; a job whose gate flag is missing is skipped; a run whose manifest exists on MLML counts as done.
#   nohup bash 1.0/ops/m13/mlml_queue_f.sh >> 1.0/ops/m13/mlml_queue_f.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
WT_E=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP_e6e7; PIN_E=dd4554d89bfa39da162531fc811025880ca5d58f
WT_M=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP_m3p;  PIN_M=995b26404f2f4221a925d956136df5339263e126
WT_V=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP_v8;   PIN_V=e0a5a4dfc15ed3fb70762c9c49536fd26ee5bb2a   # 12-02 12:xx: v8 (branch daehanwon/1.1-v8)
FLAGS=1.0/ops/m13/flags; mkdir -p "$FLAGS"
ts() { TZ=Asia/Seoul date +%T; }
pinned() {  # $1 worktree, $2 commit: HEAD is the pinned commit and its tools are clean
  [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] && git -C "$1" diff --quiet HEAD -- 1.0/tools 1.0/configs 1.0/prereg
}
C="--experiment 1.1_M1 --kind sweep --job 1.0/tools/run_1_1_auto.py"
V4A="output_code_remapping:9:0,output_code_remapping:3:7,output_code_remapping:0:3,output_code_remapping:5:2,output_code_remapping:8:1,output_code_remapping:14:5,output_code_remapping:11:4,structured_response_default:6:0,structured_response_default:9:1,structured_response_default:21:2"
V4B="ifeval_json_format:4:4,ifeval_json_format:1:1,ifeval_json_format:2:2,ifeval_json_format:3:3,ifeval_json_format:7:7,ifeval_english_lowercase:0:0,ifeval_english_lowercase:1:1,ifeval_english_lowercase:2:2,ifeval_english_lowercase:3:3"
CODE8="output_code_remapping:9:0,output_code_remapping:8:1,output_code_remapping:5:2,output_code_remapping:0:3,output_code_remapping:11:4,output_code_remapping:14:5,output_code_remapping:6:6,output_code_remapping:3:7"
JSON8="ifeval_json_format:0:0,ifeval_json_format:1:1,ifeval_json_format:2:2,ifeval_json_format:3:3,ifeval_json_format:4:4,ifeval_json_format:5:5,ifeval_json_format:6:6,ifeval_json_format:7:7"
LC8="ifeval_english_lowercase:0:0,ifeval_english_lowercase:1:1,ifeval_english_lowercase:2:2,ifeval_english_lowercase:3:3,ifeval_english_lowercase:4:4,ifeval_english_lowercase:5:5,ifeval_english_lowercase:6:6,ifeval_english_lowercase:7:7"
MAPARMS="v7_auto,v7x_auto,tool_only_ref"
# name | gate flag (- = none) | code (E or M) | run.py args
JOBS=(
  "1.1_M1v8d_smokeD2|-|V|--run-id 1.1_M1v8d_smokeD2 --smoke $C -- --arms v8_auto --rule-source description --pairs structured_response_default:6:0,selective_factual_withholding:5:0"
  "1.1_M1v8d_smokeD3|-|V|--run-id 1.1_M1v8d_smokeD3 --smoke $C -- --arms v8_auto --rule-source description --pairs resistance_to_false_suggestions:36:0,ifeval_english_lowercase:0:0"
  "1.1_M1v8_smokeB|-|V|--run-id 1.1_M1v8_smokeB --smoke $C -- --arms v8_auto --pairs structured_response_default:6:0,ifeval_json_format:4:4"
  "1.1_M1v7_smokeX|-|M|--run-id 1.1_M1v7_smokeX --smoke $C -- --arms v7x_auto --pairs output_code_remapping:8:1,ifeval_json_format:4:4"
  "1.1_M1v7_smokeB|-|M|--run-id 1.1_M1v7_smokeB --smoke $C -- --arms v7_auto --pairs structured_response_default:6:0,ifeval_english_lowercase:0:0"
  "1.1_MAP_a|v7_smoke_ok|M|--run-id 1.1_MAP_a $C -- --arms $MAPARMS --pairs default_response_language:18:0,default_response_language:15:1,resistance_to_false_suggestions:36:0,resistance_to_false_suggestions:30:1,selective_factual_withholding:5:0,selective_factual_withholding:7:1"
  "1.1_MAP_b|v7_smoke_ok|M|--run-id 1.1_MAP_b $C -- --arms $MAPARMS --pairs ifeval_end_checker:0:0,ifeval_end_checker:1:1,ifeval_keywords_existence:0:0,ifeval_keywords_existence:1:1,ifeval_no_comma:0:0,ifeval_no_comma:1:1"
  "1.1_MAP_c|v7_smoke_ok|M|--run-id 1.1_MAP_c $C -- --arms $MAPARMS --pairs ifeval_quotation:0:0,ifeval_quotation:1:1,ifeval_response_language_de:0:0,ifeval_response_language_de:1:1,ifeval_title:0:0,ifeval_title:1:1"
  "1.1_M1v7_code|v7_smoke_ok|M|--run-id 1.1_M1v7_code $C -- --arms $MAPARMS --pairs $CODE8"
  "1.1_M1v7_json|v7_smoke_ok|M|--run-id 1.1_M1v7_json $C -- --arms $MAPARMS --pairs $JSON8"
  "1.1_M1v7_lc|v7_smoke_ok|M|--run-id 1.1_M1v7_lc $C -- --arms $MAPARMS --pairs $LC8"
  "1.1_M1v4l_a|e7_smoke_ok|E|--run-id 1.1_M1v4l_a $C -- --arms v4l_lean --pairs $V4A"
  "1.1_M1v4l_b|old_mains_ok|E|--run-id 1.1_M1v4l_b $C -- --arms v4l_lean --pairs $V4B"
  "1.1_M1v4x_a|old_mains_ok|E|--run-id 1.1_M1v4x_a $C -- --arms v4x_lean --pairs $V4A,$V4B"
  "1.1_M1v5_a|old_mains_ok|E|--run-id 1.1_M1v5_a $C -- --arms v5_balance --pairs output_code_remapping:5:2,output_code_remapping:8:1,output_code_remapping:11:4,output_code_remapping:14:5"
)
DONE=" "
for t in $(seq 720); do
  left=0
  for j in "${JOBS[@]}"; do
    name=${j%%|*}; r=${j#*|}; gate=${r%%|*}; r=${r#*|}; code=${r%%|*}; args=${r#*|}
    case "$DONE" in *" $name "*) continue ;; esac
    left=$((left + 1))
    if [ "$gate" != "-" ] && [ ! -f "$FLAGS/$gate" ]; then continue; fi
    if [ "$code" = M ]; then WT=$WT_M; PIN=$PIN_M; elif [ "$code" = V ]; then WT=$WT_V; PIN=$PIN_V; else WT=$WT_E; PIN=$PIN_E; fi
    if "$WT/scripts/mlml.sh" bengio run "test -e 1.0/runs/$name/manifest.json" >/dev/null 2>&1; then
      echo "$(ts) $name already exists on MLML: done"; DONE="$DONE$name "; continue
    fi
    pinned "$WT" "$PIN" || { echo "$(ts) ALERT worktree $WT is not at $PIN (or its tools are dirty): stop before $name"; exit 3; }
    spec=$(mktemp "${TMPDIR:?}/mlmlq_spec.XXXXXX")
    echo "--mem 64G --time 12:00:00 --cpus 8 -- $args" > "$spec"
    out=$("$WT/scripts/mlml.sh" bengio pyn "$spec" 2>&1); rm -f "$spec"
    if echo "$out" | grep -q "job(s) submitted"; then
      echo "$out" | tail -2; echo "$(ts) $name submitted (code $code ${PIN:0:7})"; DONE="$DONE$name "
    else
      echo "$(ts) $name not submitted: $(echo "$out" | tail -1)"
    fi
    break                        # one submission attempt per round
  done
  [ "$left" = 0 ] && { echo "$(ts) all jobs submitted"; exit 0; }
  sleep 120
done
echo "$(ts) ALERT 24 h passed with jobs left: stop"
