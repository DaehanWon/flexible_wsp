#!/bin/bash
# main 12-02 03:1x (plan records/results/2026-12-02_0220_실험_목록과_GPU_계획.md 4차; started only after the plan's independent
# review approves): every new MLML job of 1.1 in one priority list, each submitted through the BRANCH worktree's mlml.sh
# (Flexible_WSP_e6e7, branch daehanwon/1.1-e6e7), so the MLML project folder gets one code version for all of them (run.py
# refuses --resume after a code change) and main / cs103 never see the E6·E7 code (the boundary-hash freeze, review 3 item 4).
# One job per pyn call (a call asking for two cards is refused while only one is free); a job whose gate flag is missing is
# skipped until the flag exists; a run whose manifest already exists on MLML counts as done. Every 120 s; at most 24 h.
#   nohup bash 1.0/ops/m13/mlml_queue_e.sh >> 1.0/ops/m13/mlml_queue_e.log 2>&1 &
cd "$(dirname "$0")/../../.." || exit 1   # 12-03 handover: repo-relative (was the Mac path)
WT=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP_e6e7
FLAGS=1.0/ops/m13/flags          # main writes e7_smoke_ok / e6_smoke_ok here after reading the smoke records (§4.4, §4.6)
mkdir -p "$FLAGS"
ts() { TZ=Asia/Seoul date +%T; }
[ "$(git -C "$WT" branch --show-current)" = daehanwon/1.1-e6e7 ] || { echo "$(ts) worktree not on daehanwon/1.1-e6e7: stop"; exit 2; }
PIN=dd4554d89bfa39da162531fc811025880ca5d58f   # every job of this list runs this commit (code hash 3fafcf0d; main 6d061e9 merged + v4x_lean)
pinned() { [ "$(git -C "$WT" rev-parse HEAD)" = "$PIN" ] && git -C "$WT" diff --quiet HEAD -- 1.0/tools 1.0/configs 1.0/prereg; }
pinned || { echo "$(ts) worktree HEAD is not the pinned commit $PIN (or tools are dirty): stop"; exit 2; }
CODE6="output_code_remapping:5:2,output_code_remapping:8:1,output_code_remapping:11:4,output_code_remapping:14:5,output_code_remapping:9:0,output_code_remapping:3:7,output_code_remapping:0:3"
V4_19_A="output_code_remapping:9:0,output_code_remapping:3:7,output_code_remapping:0:3,output_code_remapping:5:2,output_code_remapping:8:1,output_code_remapping:14:5,output_code_remapping:11:4,structured_response_default:6:0,structured_response_default:9:1,structured_response_default:21:2"
V4_19_B="ifeval_json_format:4:4,ifeval_json_format:1:1,ifeval_json_format:2:2,ifeval_json_format:3:3,ifeval_json_format:7:7,ifeval_english_lowercase:0:0,ifeval_english_lowercase:1:1,ifeval_english_lowercase:2:2,ifeval_english_lowercase:3:3"
COMMON="--experiment 1.1_M1 --kind sweep --job 1.0/tools/run_1_1_auto.py"
# name | gate flag (- = none) | run.py args after --mem/--time
# g_go (main 12-02 03:3x): the G draws answer "is M3 − v4 > 0 only because M3 picks the best of several tries?"; they run only
# if M3 − v4 (pooled point estimate, same pairs) is positive once M3 is complete - main writes flags/g_go then. Otherwise the
# question does not arise and the 12 GPU-hours go to the other jobs.
JOBS=(
  "1.1_M1v4l_smoke|-|--run-id 1.1_M1v4l_smoke --smoke $COMMON -- --arms v4l_lean --pairs output_code_remapping:5:2,ifeval_json_format:4:4"
  "1.1_M1v4x_smoke|-|--run-id 1.1_M1v4x_smoke --smoke $COMMON -- --arms v4x_lean --pairs output_code_remapping:5:2,ifeval_json_format:4:4"
  "1.1_M1v5_smoke|-|--run-id 1.1_M1v5_smoke --smoke $COMMON -- --arms v5_balance --pairs output_code_remapping:14:5,output_code_remapping:5:2"
  "1.1_M1v6_smoke|-|--run-id 1.1_M1v6_smoke --smoke $COMMON -- --arms v6_teacher --pairs output_code_remapping:8:1,output_code_remapping:14:5"
  "1.1_M1v4d_smoke|g_go|--run-id 1.1_M1v4d_smoke --smoke $COMMON -- --arms v4d1_form_ctrl --pairs output_code_remapping:8:1,ifeval_json_format:4:4"
  "1.1_M1v4_c1|-|--run-id 1.1_M1v4_c1 $COMMON -- --arms v4_form_ctrl,tool_only_ref --pairs output_code_remapping:6:6"
  "1.1_M1v4_c2|-|--run-id 1.1_M1v4_c2 $COMMON -- --arms v4_form_ctrl --pairs ifeval_json_format:5:5,ifeval_json_format:0:0,ifeval_json_format:6:6"
  "1.1_M1v4_c3|-|--run-id 1.1_M1v4_c3 $COMMON -- --arms v4_form_ctrl --pairs ifeval_english_lowercase:6:6,ifeval_english_lowercase:7:7,ifeval_english_lowercase:4:4,ifeval_english_lowercase:5:5"
  "1.1_M1v6_a|e8_smoke_ok|--run-id 1.1_M1v6_a $COMMON -- --arms v6_teacher --pairs output_code_remapping:5:2,output_code_remapping:8:1,output_code_remapping:11:4,output_code_remapping:14:5"
  "1.1_M1v6_b|e8_smoke_ok|--run-id 1.1_M1v6_b $COMMON -- --arms v6_teacher --pairs output_code_remapping:9:0,output_code_remapping:3:7,output_code_remapping:0:3,output_code_remapping:6:6,structured_response_default:6:0,structured_response_default:9:1,structured_response_default:21:2"
  "1.1_M1v4l_a|e7_smoke_ok|--run-id 1.1_M1v4l_a $COMMON -- --arms v4l_lean --pairs $V4_19_A"
  "1.1_M1v4l_b|e7_smoke_ok|--run-id 1.1_M1v4l_b $COMMON -- --arms v4l_lean --pairs $V4_19_B"
  "1.1_M1v4x_a|e7x_smoke_ok|--run-id 1.1_M1v4x_a $COMMON -- --arms v4x_lean --pairs $V4_19_A,$V4_19_B"
  "1.1_M1v5_a|e6_smoke_ok|--run-id 1.1_M1v5_a $COMMON -- --arms v5_balance --pairs output_code_remapping:5:2,output_code_remapping:8:1,output_code_remapping:11:4,output_code_remapping:14:5"
  "1.1_M1v5_b|e6_smoke_ok|--run-id 1.1_M1v5_b $COMMON -- --arms v5_balance --pairs output_code_remapping:9:0,output_code_remapping:3:7,output_code_remapping:0:3"
  "1.1_M1v4d_code1|g_smoke_ok|--run-id 1.1_M1v4d_code1 $COMMON -- --arms v4d1_form_ctrl,v4d2_form_ctrl,v4d3_form_ctrl --pairs output_code_remapping:9:0,output_code_remapping:3:7,output_code_remapping:0:3,output_code_remapping:5:2"
  "1.1_M1v4d_code2|g_smoke_ok|--run-id 1.1_M1v4d_code2 $COMMON -- --arms v4d1_form_ctrl,v4d2_form_ctrl,v4d3_form_ctrl --pairs output_code_remapping:8:1,output_code_remapping:14:5,output_code_remapping:11:4,output_code_remapping:6:6"
  "1.1_M1v4d_json1|g_smoke_ok|--run-id 1.1_M1v4d_json1 $COMMON -- --arms v4d1_form_ctrl,v4d2_form_ctrl,v4d3_form_ctrl --pairs ifeval_json_format:0:0,ifeval_json_format:1:1,ifeval_json_format:2:2,ifeval_json_format:3:3"
  "1.1_M1v4d_json2|g_smoke_ok|--run-id 1.1_M1v4d_json2 $COMMON -- --arms v4d1_form_ctrl,v4d2_form_ctrl,v4d3_form_ctrl --pairs ifeval_json_format:4:4,ifeval_json_format:5:5,ifeval_json_format:6:6,ifeval_json_format:7:7"
  "1.1_M1v4d_lc1|g_smoke_ok|--run-id 1.1_M1v4d_lc1 $COMMON -- --arms v4d1_form_ctrl,v4d2_form_ctrl,v4d3_form_ctrl --pairs ifeval_english_lowercase:0:0,ifeval_english_lowercase:1:1,ifeval_english_lowercase:2:2,ifeval_english_lowercase:3:3"
  "1.1_M1v4d_lc2|g_smoke_ok|--run-id 1.1_M1v4d_lc2 $COMMON -- --arms v4d1_form_ctrl,v4d2_form_ctrl,v4d3_form_ctrl --pairs ifeval_english_lowercase:4:4,ifeval_english_lowercase:5:5,ifeval_english_lowercase:6:6,ifeval_english_lowercase:7:7"
)
DONE=" "
for t in $(seq 720); do
  left=0
  for j in "${JOBS[@]}"; do
    name=${j%%|*}; rest=${j#*|}; gate=${rest%%|*}; args=${rest#*|}
    case "$DONE" in *" $name "*) continue ;; esac
    left=$((left + 1))
    if [ "$gate" != "-" ] && [ ! -f "$FLAGS/$gate" ]; then continue; fi
    if "$WT/scripts/mlml.sh" bengio run "test -e 1.0/runs/$name/manifest.json" >/dev/null 2>&1; then
      echo "$(ts) $name already exists on MLML: done"; DONE="$DONE$name "; continue
    fi
    pinned || { echo "$(ts) ALERT worktree HEAD moved off $PIN: stop before $name"; exit 3; }
    spec=$(mktemp "${TMPDIR:?}/mlmlq_spec.XXXXXX")
    echo "--mem 64G --time 12:00:00 --cpus 8 -- $args" > "$spec"
    out=$("$WT/scripts/mlml.sh" bengio pyn "$spec" 2>&1); rm -f "$spec"
    if echo "$out" | grep -q "job(s) submitted"; then
      echo "$out" | tail -3; echo "$(ts) $name submitted"; DONE="$DONE$name "
    else
      echo "$(ts) $name not submitted: $(echo "$out" | tail -1)"
    fi
    break                        # one submission attempt per round (the queue-read rule is kept by mlml.sh's own stamp)
  done
  [ "$left" = 0 ] && { echo "$(ts) all jobs submitted"; exit 0; }
  sleep 120
done
echo "$(ts) ALERT 24 h passed with jobs left: stop"
