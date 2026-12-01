#!/bin/bash
# ops agent (12-01 19:xx): the main_12 -> main_13 hand-over at the stage boundary. Run ONLY on main's go, from the Mac,
# in the background:  bash 1.0/ops/main13/go.sh [phase]   phases: all (default) | refs (D only: wait for GPU1-3, launch) | r (R after D ends)
# Every step checks before it acts; it stops (exit != 0) at the first thing that is not as expected.
set -u
SP=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)   # this folder: check.py, smallsrv.py
REPO=/Users/daehan/KAIST/courses/2026F/AIC330_llm/Introduction_LLM/Flexible_WSP
cd "$REPO" || exit 1
PHASE=${1:-all}
G1=GPU-50776127-27b1-9aa1-3419-85b292da4f04
G2=GPU-37da427c-e23c-7d0f-9283-075083ce9ac9
G3=GPU-a7b392fa-70f7-934d-38c5-898360e57d31
TASKS=structured_response_default,output_code_remapping,ifeval_english_lowercase,ifeval_json_format,counterfact_P131,counterfact_P138,counterfact_P1412,counterfact_P159,counterfact_P19,counterfact_P27,counterfact_P30,counterfact_P36,counterfact_P364,counterfact_P37,counterfact_P495
D=counterfact_P131,counterfact_P19,counterfact_P27,counterfact_P30,counterfact_P364,counterfact_P495,counterfact_P138
R=counterfact_P1412,counterfact_P159,counterfact_P36,counterfact_P37
SD=/data/daehan/Flexible_WSP/1.0/runs/1.0_A_sel_iwb/sessions
A_COMMON="--stages all --sources counterfact --selection-shard 0/4 --selection-shard-sources counterfact --sessions-dir $SD"
ts() { TZ=Asia/Seoul date '+%H:%M:%S'; }
say() { echo "$(ts) $*"; }
check() { scripts/cs103.sh run "cat > tmp/ops_agent/m13_check.py && .venv/bin/python tmp/ops_agent/m13_check.py $1" < "$SP/check.py"; }
term_run() {  # run id, expected words in the run.py cmdline: TERM the run.py wrapper of that run, after checking its cmdline
  local rid=$1 out
  out=$(scripts/cs103.sh run "pid=\$(head -1 1.0/runs/$rid/.lock 2>/dev/null); [ -n \"\$pid\" ] || { echo NOLOCK; exit 0; }; c=\$(tr '\0' ' ' < /proc/\$pid/cmdline 2>/dev/null); case \"\$c\" in *run.py*--run-id\ $rid\ *) kill -TERM \$pid && echo TERM \$pid ;; *) echo MISMATCH \$pid \"\$c\" ;; esac")
  say "term $rid: $out"
  case "$out" in TERM*|NOLOCK*) return 0 ;; *) return 1 ;; esac
}

if [ "$PHASE" = all ]; then
  c=$(check 1.0_BC_main_12); say "precheck: $c"
  echo "$c" | grep -q '"boundary": true' || { say "NOT at the boundary (120b or 2B sessions left): stop"; exit 2; }
  git -C "$REPO" fetch -q origin
  git -C "$REPO" log --oneline -1 ops/main13 >/dev/null 2>&1 || { say "branch ops/main13 missing"; exit 3; }
  # 1. the queue wrapper (sessions and servers were started with start_new_session and keep running)
  term_run 1.0_BC_main_12 || exit 4
  for i in $(seq 30); do scripts/cs103.sh run "test -e 1.0/runs/1.0_BC_main_12/.lock" || break; sleep 5; done
  # 2. the CounterFact runner's wrapper: its driver ends, its current worker finishes its episode group (no session cut)
  term_run 1.0_A_main_cf5 || exit 5
  # 3. a small server that main_12 left on GPU1-3 with sessions of its editor still waiting (0.8b on GPU1) would be
  # adopted there and keep the card from the runners: stop it now, when no session of its editor runs (none is cut)
  for i in $(seq 20); do
    o=$(scripts/cs103.sh run "cat > tmp/ops_agent/m13_smallsrv.py && .venv/bin/python tmp/ops_agent/m13_smallsrv.py 1.0_BC_main_12 --do" < "$SP/smallsrv.py")
    say "small servers on GPU1-3: ${o:-none}"
    echo "$o" | grep -q KEEP || break            # a running 0.8B session is short (~1 min): wait for it, then stop
    sleep 30
  done
  # 4. main_13: merge the prepared branch, push, launch (launch10 pushes to cs103 and refuses uncommitted tools/configs)
  git -C "$REPO" merge --no-ff -m "ops: 1.0_BC main_13 (단계 경계 교체) - 4B·20b·0.8B는 GPU4, GPU1~3은 CounterFact 참조선

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" ops/main13 || { say "merge failed"; exit 6; }
  git -C "$REPO" push -q origin main || { say "push failed"; exit 7; }
  scripts/cs103.sh launch10 --run-id 1.0_BC_main_13 --job 1.0/tools/schedule.py --config 1.0/configs/schedule.yaml \
    --kind sweep --gpus none -- --only-tasks $TASKS --adopt-servers 1.0_BC_main_12 || { say "launch10 main_13 failed"; exit 8; }
  sleep 90
  scripts/cs103.sh run "tail -n 25 1.0/runs/1.0_BC_main_13/log.txt"
fi

# 5. the CounterFact runner D, after GPU1-3 are clear (17:32 order rule): no queue session or server there, cf5's last
# worker done, each card < 2 GiB used. D: the seven 1.0_D candidate tasks, position answer and validation first
# (--defer-main-arms tool_only,random_search), two workers on each of GPU1-3. One 1.0_A runner per card at a time
# (gpu_plan.md, verifier 4a4ae57), so R (the other four tasks) follows on the same cards when D has ended (phase r).
if [ "$PHASE" = all ] || [ "$PHASE" = refs ]; then
  for i in $(seq 120); do
    c=$(check 1.0_BC_main_13); say "wait: $(echo "$c" | cut -c1-400)"
    echo "$c" | grep -q '"clear_for_refs": true' && break
    [ "$i" = 120 ] && { say "GPU1-3 not clear after 120 checks: stop, report"; exit 9; }
    sleep 60
  done
  CS103_DEVICES=$G1,$G2,$G3 scripts/cs103.sh launch10 --run-id 1.0_A_main_cf6_D --job 1.0/tools/run_1_0_A.py \
    --config 1.0/configs/1_0_A.yaml -- $A_COMMON --only-tasks $D --defer-main-arms tool_only,random_search \
    --slots $G1:2,$G2:2,$G3:2 || { say "launch D failed"; exit 10; }
  sleep 150
  scripts/cs103.sh run "tail -n 8 1.0/runs/1.0_A_main_cf6_D/log.txt"
  say "D launched"
fi
# 6. phase r: R on the same cards once D's wrapper has ended (its .lock gone) and its last workers are done
if [ "$PHASE" = r ]; then
  for i in $(seq 600); do
    scripts/cs103.sh run "test -e 1.0/runs/1.0_A_main_cf6_D/.lock" || break
    sleep 60
  done
  c=$(scripts/cs103.sh run "cat > tmp/ops_agent/m13_check.py && .venv/bin/python tmp/ops_agent/m13_check.py 1.0_BC_main_13 1.0_A_main_cf6_D" < "$SP/check.py")
  say "before R: $(echo "$c" | cut -c1-400)"
  echo "$c" | grep -q '"clear_for_refs": true' || { say "GPU1-3 not clear for R: stop, report"; exit 12; }
  CS103_DEVICES=$G1,$G2,$G3 scripts/cs103.sh launch10 --run-id 1.0_A_main_cf6_R --job 1.0/tools/run_1_0_A.py \
    --config 1.0/configs/1_0_A.yaml -- $A_COMMON --only-tasks $R --slots $G1:2,$G2:2,$G3:2 || { say "launch R failed"; exit 11; }
  sleep 150
  scripts/cs103.sh run "tail -n 8 1.0/runs/1.0_A_main_cf6_R/log.txt"
  say "R launched"
fi
